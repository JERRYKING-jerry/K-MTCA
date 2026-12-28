import pandas as pd
import numpy as np
from collections import defaultdict
import os
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')


def build_traditional_social_graph(stay_points_df, poi_data_df, output_path="../data/traditional_social_graph.xlsx"):
    """
    基于真实数据构建传统社会关系图
    基于用户在相同时间、相同地点的共现关系建立社会连接
    """

    print("开始构建社会关系图...")

    # 确保数据文件夹存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 1. 数据预处理：重命名列以匹配代码逻辑
    stay_points_df = stay_points_df.copy()

    # 重命名列以匹配代码中的列名
    column_mapping = {
        'st_date': 'start_time',
        'en_date': 'end_time',
        'person_id': 'person_id',
        'poi_id': 'poi_id',
        'lat': 'lat',
        'lon': 'lon',
        'dura': 'duration_seconds',
        'emo': 'emotion_label'
    }

    # 重命名列
    for old_col, new_col in column_mapping.items():
        if old_col in stay_points_df.columns:
            stay_points_df.rename(columns={old_col: new_col}, inplace=True)

    # 2. 确保时间格式正确
    # 尝试不同的日期格式解析
    date_formats = ['%Y/%m/%d %H:%M', '%Y-%m-%d %H:%M:%S', '%Y/%m/%d %H:%M:%S']

    def parse_date(date_str):
        if pd.isna(date_str):
            return pd.NaT
        for fmt in date_formats:
            try:
                return datetime.strptime(str(date_str), fmt)
            except ValueError:
                continue
        # 如果都不行，尝试pandas的自动解析
        try:
            return pd.to_datetime(date_str)
        except:
            return pd.NaT

    # 解析时间列
    stay_points_df['start_time'] = stay_points_df['start_time'].apply(parse_date)
    stay_points_df['end_time'] = stay_points_df['end_time'].apply(parse_date)

    # 移除无法解析时间的行
    original_len = len(stay_points_df)
    stay_points_df = stay_points_df.dropna(subset=['start_time', 'end_time'])
    if len(stay_points_df) < original_len:
        print(f"移除了 {original_len - len(stay_points_df)} 行无法解析时间的记录")

    # 3. 提取日期和小时信息
    stay_points_df['date'] = stay_points_df['start_time'].dt.date
    stay_points_df['hour'] = stay_points_df['start_time'].dt.hour

    # 4. 准备POI数据
    # 处理POI数据，重命名列
    poi_data_df = poi_data_df.copy()
    poi_column_mapping = {
        'poi-id': 'poi_id',
        'lat': 'lat',
        'lon': 'lon',
        'name': 'poi_name',
        'category': 'poi_type'
    }

    for old_col, new_col in poi_column_mapping.items():
        if old_col in poi_data_df.columns:
            poi_data_df.rename(columns={old_col: new_col}, inplace=True)

    # 5. 定义时间窗口（单位为小时）
    time_window_hours = 1.0  # 1小时内视为同时出现

    # 6. 构建共现关系
    social_edges = []  # 存储社会关系边

    print("正在分析用户共现关系...")

    # 按日期和POI分组
    grouped = stay_points_df.groupby(['date', 'poi_id'])
    total_groups = len(stay_points_df.groupby(['date', 'poi_id']).groups)

    for idx, ((date, poi_id), group) in enumerate(grouped):
        if idx % 100 == 0 and total_groups > 100:
            print(f"处理进度: {idx}/{total_groups} 个日期-POI组合")

        users_in_group = list(group['person_id'].unique())

        if len(users_in_group) < 2:
            continue  # 至少需要2个用户才能建立社会关系

        # 按用户分组，获取每个用户在该POI的停留时间
        user_time_ranges = {}
        for user_id in users_in_group:
            user_visits = group[group['person_id'] == user_id]
            # 合并用户在该POI的所有停留时间
            time_ranges = []
            for _, visit in user_visits.iterrows():
                start = visit['start_time']
                end = visit['end_time']
                time_ranges.append((start, end))
            user_time_ranges[user_id] = time_ranges

        # 检查用户之间的时间重叠
        for i in range(len(users_in_group)):
            for j in range(i + 1, len(users_in_group)):
                user1 = users_in_group[i]
                user2 = users_in_group[j]

                # 计算用户1和用户2的时间重叠程度
                total_overlap = 0
                overlap_count = 0

                for time_range1 in user_time_ranges[user1]:
                    for time_range2 in user_time_ranges[user2]:
                        start1, end1 = time_range1
                        start2, end2 = time_range2

                        # 计算时间重叠
                        overlap_start = max(start1, start2)
                        overlap_end = min(end1, end2)

                        if overlap_start < overlap_end:
                            # 计算重叠时间（小时）
                            overlap_hours = (overlap_end - overlap_start).total_seconds() / 3600
                            total_overlap += overlap_hours
                            overlap_count += 1

                # 如果总重叠时间超过阈值，则建立社会连接
                if total_overlap >= time_window_hours and overlap_count > 0:
                    # 计算连接强度（基于重叠时间和共同访问次数）
                    strength = min(total_overlap / (time_window_hours * overlap_count), 1.0)  # 归一化到0-1

                    # 获取POI信息
                    poi_info = poi_data_df[poi_data_df['poi_id'] == poi_id]
                    if not poi_info.empty:
                        poi_name = poi_info['poi_name'].iloc[0]
                        poi_type = poi_info['poi_type'].iloc[0]
                    else:
                        poi_name = f"POI_{poi_id}"
                        poi_type = "unknown"

                    # 添加社会关系边
                    social_edges.append({
                        'user_id_1': user1,
                        'user_id_2': user2,
                        'poi_id': poi_id,
                        'poi_name': poi_name,
                        'poi_type': poi_type,
                        'date': date,
                        'overlap_hours': total_overlap,
                        'overlap_count': overlap_count,
                        'strength': strength,
                        'interaction_type': 'co-occurrence'
                    })

    # 7. 创建社会关系图DataFrame
    if not social_edges:
        print("警告：未发现社会关系，创建空的社会图")
        # 创建空DataFrame
        empty_social_graph = pd.DataFrame(columns=[
            'user_id_1', 'user_id_2', 'total_overlap_hours',
            'avg_strength', 'co_occurrence_count', 'shared_poi_count',
            'first_interaction_date', 'last_interaction_date'
        ])
        empty_social_graph.to_excel(output_path, index=False)
        print(f"空的社会图已保存到: {output_path}")
        return

    social_graph_edges = pd.DataFrame(social_edges)

    print(f"发现 {len(social_graph_edges)} 条初始社会关系")

    # 8. 聚合社会关系（相同用户对可能在不同POI/日期有多次共现）
    # 标准化用户对：确保user_id_1 < user_id_2
    def normalize_user_pair(row):
        u1, u2 = row['user_id_1'], row['user_id_2']
        return (min(u1, u2), max(u1, u2))

    social_graph_edges['user_pair'] = social_graph_edges.apply(normalize_user_pair, axis=1)
    social_graph_edges['user_id_1'] = social_graph_edges['user_pair'].apply(lambda x: x[0])
    social_graph_edges['user_id_2'] = social_graph_edges['user_pair'].apply(lambda x: x[1])

    # 按用户对分组聚合
    aggregated_edges = []

    print("正在聚合社会关系...")
    grouped_edges = social_graph_edges.groupby(['user_id_1', 'user_id_2'])

    for (user1, user2), group in grouped_edges:
        aggregated_edges.append({
            'user_id_1': user1,
            'user_id_2': user2,
            'total_overlap_hours': group['overlap_hours'].sum(),
            'avg_strength': group['strength'].mean(),
            'co_occurrence_count': len(group),
            'shared_poi_count': group['poi_id'].nunique(),
            'shared_poi_types': ', '.join(sorted(group['poi_type'].unique())),
            'first_interaction_date': group['date'].min(),
            'last_interaction_date': group['date'].max(),
            'example_poi': group.iloc[0]['poi_name'] if not group.empty else 'unknown',
            'total_overlap_events': group['overlap_count'].sum()
        })

    # 9. 创建最终的社会图
    social_graph = pd.DataFrame(aggregated_edges)

    # 按连接强度排序
    social_graph = social_graph.sort_values('avg_strength', ascending=False)

    # 10. 计算社会特征（节点级别）
    user_stats = defaultdict(lambda: {'degree': 0, 'total_interaction': 0, 'unique_connections': set()})

    for _, row in social_graph.iterrows():
        user1, user2 = row['user_id_1'], row['user_id_2']

        user_stats[user1]['degree'] += 1
        user_stats[user1]['total_interaction'] += row['total_overlap_hours']
        user_stats[user1]['unique_connections'].add(user2)

        user_stats[user2]['degree'] += 1
        user_stats[user2]['total_interaction'] += row['total_overlap_hours']
        user_stats[user2]['unique_connections'].add(user1)

    # 创建节点特征表
    node_features = []
    all_users = set(stay_points_df['person_id'].unique()).union(set(user_stats.keys()))

    for user_id in all_users:
        stats = user_stats[user_id]
        node_features.append({
            'user_id': user_id,
            'social_degree': stats['degree'],
            'interaction_cnt': len(stats['unique_connections']),
            'total_interaction_hours': stats['total_interaction'],
            'avg_interaction_per_connection': stats['total_interaction'] / stats['degree'] if stats['degree'] > 0 else 0
        })

    node_features_df = pd.DataFrame(node_features)

    # 11. 保存社会图
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # 保存社会边
        social_graph.to_excel(writer, sheet_name='Social_Edges', index=False)

        # 保存节点特征
        node_features_df.to_excel(writer, sheet_name='Node_Features', index=False)

        # 添加统计信息sheet
        stats_data = {
            'Metric': [
                '总用户数', '总社会连接数',
                '平均社会度', '最大社会度',
                '总交互小时数', '平均连接强度',
                '有社会连接的用户数', '无社会连接的用户数'
            ],
            'Value': [
                len(node_features_df),
                len(social_graph),
                node_features_df['social_degree'].mean(),
                node_features_df['social_degree'].max(),
                node_features_df['total_interaction_hours'].sum(),
                social_graph['avg_strength'].mean() if len(social_graph) > 0 else 0,
                len(node_features_df[node_features_df['social_degree'] > 0]),
                len(node_features_df[node_features_df['social_degree'] == 0])
            ]
        }
        stats_df = pd.DataFrame(stats_data)
        stats_df.to_excel(writer, sheet_name='Statistics', index=False)

    print(f"\n社会图已成功构建并保存到: {output_path}")
    print(f"用户总数: {len(node_features_df)}")
    print(f"社会连接总数: {len(social_graph)}")
    print(f"有社会连接的用户数: {len(node_features_df[node_features_df['social_degree'] > 0])}")
    print(f"无社会连接的用户数: {len(node_features_df[node_features_df['social_degree'] == 0])}")
    print(f"平均社会度: {node_features_df['social_degree'].mean():.2f}")
    print(f"最大社会度: {node_features_df['social_degree'].max()}")


def main():
    """
    主函数：加载数据并构建社会图
    """
    print("=" * 60)
    print("社会关系图构建系统")
    print("=" * 60)

    # 1. 加载停留点检测数据
    stay_points_path = "../data/stay_points.xlsx"
    poi_data_path = "../data/POI_data.txt"

    try:
        print(f"正在读取停留点数据: {stay_points_path}")
        # 读取Excel文件
        stay_points_df = pd.read_excel(stay_points_path)
        print(f"停留点数据读取成功！形状: {stay_points_df.shape}")
        print(f"列名: {list(stay_points_df.columns)}")

        # 2. 加载POI数据
        print(f"\n正在读取POI数据: {poi_data_path}")
        # 读取制表符分隔的文本文件
        poi_data_df = pd.read_csv(poi_data_path, sep='\t')
        print(f"POI数据读取成功！形状: {poi_data_df.shape}")
        print(f"列名: {list(poi_data_df.columns)}")

        # 3. 构建社会图
        print("\n" + "=" * 60)
        print("开始构建社会关系图...")

        build_traditional_social_graph(
            stay_points_df,
            poi_data_df,
            output_path="../data/traditional_social_graph.xlsx"
        )

        print("\n" + "=" * 60)
        print("社会关系图构建完成！")
        print("=" * 60)

    except FileNotFoundError as e:
        print(f"错误：文件未找到 - {e}")
        print("请确保以下文件存在:")
        print("1. ../data/stay_points.xlsx - 停留点检测结果")
        print("2. ../data/POI_data.txt - POI数据")
    except Exception as e:
        print(f"错误：{e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 运行主函数
    main()