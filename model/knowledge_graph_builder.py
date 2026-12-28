# model/knowledge_graph_builder.py
# ============================================================
# 知识图谱构建器（从停留点 social_graph 与 interaction_graph 构建 KG）
# 修改说明：
# 1. 使用映射文件将社交图中的长ID转换为真实的person_id(1,2,3,4)
# 2. 正确识别和表示组合关系（如101,11）
# 3. 确保知识图谱只包含真实用户节点
# ============================================================
import math
import os
import logging
import json
import pickle
from collections import defaultdict

import networkx as nx
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

logger = logging.getLogger("EmotionDetect.kg_builder")


# ========== 辅助函数 ==========
def haversine_m(lat1, lon1, lat2, lon2):
    """haversine distance in meters"""
    R = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * (math.sin(dlambda / 2.0) ** 2)
    return 2 * R * math.asin(math.sqrt(a))


def load_id_mapping(mapping_path):
    """
    加载ID映射文件，支持两种格式：
    1. 新版：包含person_to_long_id和group_mapping
       {"person_to_long_id": {"1": "example_user_id", ...},
        "group_mapping": {"101": ["2", "4"], ...}}
    2. 旧版：直接是person_id -> user_id的映射
    """
    mapping = {}
    reverse_mapping = {}
    group_mapping = {}

    try:
        if os.path.exists(mapping_path):
            with open(mapping_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 判断是旧版格式还是新版格式
            if "person_to_long_id" in data:
                # 新版格式
                person_to_long = data.get("person_to_long_id", {})
                group_mapping = data.get("group_mapping", {})

                # 创建正向映射（person->long_id）
                for person_id, long_id in person_to_long.items():
                    person_id_str = str(person_id)
                    long_id_str = str(long_id)
                    mapping[person_id_str] = long_id_str
                    reverse_mapping[long_id_str] = person_id_str

                logger.info(f"加载新版ID映射成功: {len(mapping)} 个人员映射, {len(group_mapping)} 个组合关系")

            else:
                # 旧版格式：直接是person->user的映射
                for person_id, user_id in data.items():
                    person_id_str = str(person_id)
                    user_id_str = str(user_id)
                    mapping[person_id_str] = user_id_str
                    reverse_mapping[user_id_str] = person_id_str

                logger.info(f"加载旧版ID映射成功: {len(mapping)} 个映射关系")
                logger.info(f"映射示例: {dict(list(mapping.items())[:3])}")

    except Exception as e:
        logger.error(f"加载ID映射失败: {e}")

    return mapping, reverse_mapping, group_mapping


def extract_group_mapping_from_social(social_df):
    """
    从social.xlsx数据中提取组合关系
    返回: {组合ID: [成员person_id列表]}
    例如: {"101": ["2", "4"], "11": ["3", "4"]}
    """
    group_mapping = {}

    if social_df is None or social_df.empty:
        return group_mapping

    # 确保有必要的列
    if "user_id" not in social_df.columns or "person_id" not in social_df.columns:
        logger.warning("social_df缺少user_id或person_id列")
        return group_mapping

    for _, row in social_df.iterrows():
        group_id = str(row.get('user_id', ''))
        person_id = str(row.get('person_id', ''))

        if group_id and person_id:
            if group_id not in group_mapping:
                group_mapping[group_id] = set()
            group_mapping[group_id].add(person_id)

    # 转换为列表并过滤空值
    result = {g: list(members) for g, members in group_mapping.items() if members}

    logger.info(f"提取到 {len(result)} 个组合关系")
    for group_id, members in list(result.items())[:5]:
        logger.info(f"  组合 {group_id}: {members}")

    return result


def convert_graph_nodes(G, reverse_mapping):
    """
    将图中的节点从长ID转换为person_id，更具泛化性
    参数:
        G: 原始图（节点为原始用户ID）
        reverse_mapping: 反向映射 {长ID: person_id}
    返回:
        转换后的图（节点为person_id，如1,2,3,4或其他）
    """
    if G is None:
        return nx.Graph()

    converted_G = nx.Graph()

    # 获取所有已知的person_id（从reverse_mapping的values）
    known_person_ids = set(reverse_mapping.values())
    logger.debug(f"已知的person_id集合: {known_person_ids}")

    # 转换节点
    for node, data in G.nodes(data=True):
        node_str = str(node)

        # 查找映射
        if node_str in reverse_mapping:
            # 如果节点在反向映射中，使用映射后的person_id
            new_node = reverse_mapping[node_str]
            converted_G.add_node(new_node, **data)
        elif node_str in known_person_ids:
            # 如果节点本身已经是person_id，直接使用
            new_node = node_str
            converted_G.add_node(new_node, **data)
        else:
            # 检查是否是数字组合ID（如101, 11等），跳过这些组合节点
            # 组合节点会在build_knowledge_graph中单独创建
            if node_str.isdigit() and len(node_str) <= 10:  # 假设组合ID是数字且长度合理
                # 检查是否是组合ID的格式（不是单个数字，且不是长ID）
                # 长ID通常更长，而组合ID通常是较短的2-3位数字
                if 2 <= len(node_str) <= 4 and node_str not in known_person_ids:
                    logger.debug(f"跳过可能的组合ID节点: {node_str}")
                    continue
                else:
                    # 可能是其他类型的节点，记录警告
                    logger.warning(f"无法映射的节点（可能是无效的person_id或组合ID）: {node_str}")
                    continue
            else:
                # 非数字节点，可能是其他类型的节点（如POI节点等）
                logger.debug(f"跳过非person_id节点: {node_str}")
                continue

    # 转换边
    for u, v, data in G.edges(data=True):
        u_str, v_str = str(u), str(v)

        # 查找映射
        new_u = reverse_mapping.get(u_str, None)
        new_v = reverse_mapping.get(v_str, None)

        # 如果节点不在reverse_mapping中，但它是已知的person_id，也接受
        if not new_u and u_str in known_person_ids:
            new_u = u_str
        if not new_v and v_str in known_person_ids:
            new_v = v_str

        if new_u and new_v:
            # 如果边已存在，合并权重
            if converted_G.has_edge(new_u, new_v):
                converted_G[new_u][new_v]["weight"] += data.get("weight", 1.0)
            else:
                converted_G.add_edge(new_u, new_v, **data)

    logger.info(f"图节点转换完成: 原始节点 {G.number_of_nodes()} -> 转换后 {converted_G.number_of_nodes()}")
    return converted_G


def build_knowledge_graph(stay_df, social_graph, entropy_dict=None,
                          interaction_graph=None, poi_df=None,
                          mapping_path=None, social_df=None):
    """
    构建知识图谱（返回 networkx.Graph 或 DiGraph）
    修改点：
    1. 使用映射文件将长ID转换为person_id(1,2,3,4)
    2. 正确处理组合关系
    3. 确保只有真实用户节点

    参数：
      stay_df: 停留点表（含 person_id, lat, lon, cluster, PA_i/poi_id 可选）
      social_graph: 用户-用户 social graph（networkx），可能包含长ID
      entropy_dict: dict user -> entropy
      interaction_graph: 可选的 interaction_graph（networkx），可能包含长ID
      poi_df: POI 表（可选，用于生成 POI 节点的名称/类别）
      mapping_path: 映射文件路径（如 person_to_user_map.json）
      social_df: 原始的social.xlsx数据（用于提取组合关系）

    返回：KG (networkx.Graph)
    """
    KG = nx.Graph()

    try:
        # 1. 加载ID映射
        id_mapping, reverse_mapping, loaded_group_mapping = {}, {}, {}
        if mapping_path:
            id_mapping, reverse_mapping, loaded_group_mapping = load_id_mapping(mapping_path)

        # 2. 提取组合关系
        group_mapping = loaded_group_mapping
        if not group_mapping and social_df is not None:
            group_mapping = extract_group_mapping_from_social(social_df)

        # 3. 转换图中的节点ID
        converted_social_graph = convert_graph_nodes(social_graph, reverse_mapping) if social_graph else None
        converted_interaction_graph = convert_graph_nodes(interaction_graph,
                                                          reverse_mapping) if interaction_graph else None

        # 4. 确定真实用户ID集合（更具泛化性）
        # 从id_mapping的keys获取所有已知的person_id
        real_users = set(id_mapping.keys())

        # 如果没有从mapping获取到，尝试从转换后的图中获取
        if not real_users and converted_social_graph is not None:
            # 从转换后的社交图中提取节点作为真实用户
            for node in converted_social_graph.nodes():
                if isinstance(node, str) and node.startswith("U_"):
                    real_users.add(node.replace("U_", ""))

        # 如果还是没有，使用默认值（向后兼容）
        if not real_users:
            logger.warning("无法确定真实用户ID，使用默认值1-4")
            real_users = set(["1", "2", "3", "4"])

        logger.info(f"确定的真实用户ID: {real_users}")

        # 5. 添加用户节点
        for uid in real_users:
            KG.add_node(f"U_{uid}", type="user", id=uid, is_real_user=True)

            # 添加熵节点（如果存在）
            if entropy_dict and uid in entropy_dict:
                entropy_value = float(entropy_dict.get(uid, 0.0))
                KG.add_node(f"Entropy_{uid}", type="entropy", value=entropy_value)
                KG.add_edge(f"U_{uid}", f"Entropy_{uid}", rel="has_entropy", weight=1.0)

        # 6. 添加组合节点（组合关系）
        for group_id, members in group_mapping.items():
            # 检查成员是否都是真实用户
            real_members = [m for m in members if m in real_users]
            if len(real_members) >= 2:  # 至少2个成员才创建组合节点
                KG.add_node(f"G_{group_id}", type="group", id=group_id,
                            member_count=len(real_members), is_group=True)

                # 添加成员关系
                for member in real_members:
                    KG.add_edge(f"U_{member}", f"G_{group_id}",
                                rel="member_of", weight=1.0)

        # 7. cluster 节点（若存在）
        if stay_df is not None and "cluster" in stay_df.columns:
            for c in sorted(list(stay_df["cluster"].dropna().unique())):
                cluster_id = int(c)
                KG.add_node(f"C_{cluster_id}", type="cluster", id=cluster_id)

        # 8. POI 节点
        poi_col = None
        if poi_df is not None and not poi_df.empty:
            # 假设 poi_df 有 poi_id/name/category/lat/lon
            for _, r in poi_df.iterrows():
                pid = str(r.get("poi_id", ""))
                if pid:  # 非空
                    KG.add_node(f"POI_{pid}", type="poi", id=pid,
                                name=str(r.get("name", "")),
                                category=str(r.get("category", "")))
            poi_col = "poi_id"
        else:
            # 尝试从 stay_df 找到可能的 poi 列
            if stay_df is not None:
                for c in ['PA_i', 'poi_id', 'PAi', 'PA_i']:
                    if c in stay_df.columns:
                        poi_col = c
                        break
                if poi_col:
                    for pid in pd.Series(stay_df[poi_col].dropna().astype(str).unique()):
                        if pid:  # 非空
                            KG.add_node(f"POI_{pid}", type="poi", id=str(pid))

        # 9. 连接 U_<user> -> C_<cluster> (visit) & U_<user> -> POI_<pid> (visit)
        if stay_df is not None and not stay_df.empty:
            for _, r in stay_df.iterrows():
                # 提取用户ID
                raw_uid = str(r.get("person_id", ""))

                # 尝试映射到真实用户ID
                if raw_uid in reverse_mapping:
                    uid = reverse_mapping[raw_uid]
                elif raw_uid in real_users:
                    uid = raw_uid
                else:
                    continue  # 不是有效用户

                if uid not in real_users:
                    continue

                # 添加聚类访问关系
                if "cluster" in r and pd.notna(r.get("cluster")):
                    try:
                        cluster_id = int(r.get('cluster'))
                        if f"C_{cluster_id}" in KG:
                            KG.add_edge(f"U_{uid}", f"C_{cluster_id}", rel="visit")
                    except Exception:
                        pass

                # 添加POI访问关系
                if poi_col and pd.notna(r.get(poi_col)):
                    pid = str(r.get(poi_col))
                    if pid and f"POI_{pid}" in KG:
                        KG.add_edge(f"U_{uid}", f"POI_{pid}", rel="visit")

        # 10. 添加转换后的社交图边 -> KG (rel='social')
        if converted_social_graph is not None:
            for u, v, d in converted_social_graph.edges(data=True):
                u_str, v_str = str(u), str(v)

                # 确保是真实用户
                if u_str in real_users and v_str in real_users:
                    weight = float(d.get("weight", 1.0))
                    KG.add_edge(f"U_{u_str}", f"U_{v_str}",
                                rel="social", weight=weight, source="social_graph")

        # 11. 添加转换后的交互图边 -> KG (rel='interaction')
        if converted_interaction_graph is not None:
            for u, v, d in converted_interaction_graph.edges(data=True):
                u_str, v_str = str(u), str(v)

                # 确保是真实用户
                if u_str in real_users and v_str in real_users:
                    weight = float(d.get("weight", 1.0))

                    # 检查是否已有边，如果有则合并
                    if KG.has_edge(f"U_{u_str}", f"U_{v_str}"):
                        # 如果已有social边，添加interaction边属性
                        KG[f"U_{u_str}"][f"U_{v_str}"]["rel"] = "social_and_interaction"
                        KG[f"U_{u_str}"][f"U_{v_str}"]["interaction_weight"] = weight
                        # 合并权重
                        existing_weight = KG[f"U_{u_str}"][f"U_{v_str}"].get("weight", 0.0)
                        KG[f"U_{u_str}"][f"U_{v_str}"]["weight"] = existing_weight + weight * 0.5
                    else:
                        KG.add_edge(f"U_{u_str}", f"U_{v_str}",
                                    rel="interaction", weight=weight, source="interaction_graph")

        # 12. 对 POI 节点间加近邻关系（可选：基于地理距离）
        try:
            poi_nodes = [n for n, d in KG.nodes(data=True) if d.get("type") == "poi"]
            if poi_nodes and poi_df is not None and not poi_df.empty:
                # build id->(lat,lon)
                coords = {}
                for _, r in poi_df.iterrows():
                    pid = str(r.get("poi_id", ""))
                    try:
                        coords[pid] = (float(r.get("lat", np.nan)), float(r.get("lon", np.nan)))
                    except Exception:
                        coords[pid] = (None, None)

                # connect POI pairs within 200m
                for i in range(len(poi_nodes)):
                    pi = poi_nodes[i]
                    pid_i = pi.replace("POI_", "")
                    if pid_i not in coords:
                        continue

                    for j in range(i + 1, len(poi_nodes)):
                        pj = poi_nodes[j]
                        pid_j = pj.replace("POI_", "")
                        if pid_j not in coords:
                            continue

                        lat_i, lon_i = coords[pid_i]
                        lat_j, lon_j = coords[pid_j]

                        if lat_i is None or lat_j is None:
                            continue

                        dist = haversine_m(lat_i, lon_i, lat_j, lon_j)
                        if dist <= 200:
                            KG.add_edge(pi, pj, rel="near", weight=float(dist), distance_m=float(dist))
        except Exception:
            # 非致命错误
            logger.exception("添加POI近邻关系时出错")

        # 13. 添加用户间的组合共现关系（基于组合节点）
        # 如果两个用户在同一个组合中，添加co_occurrence边
        for group_id, members in group_mapping.items():
            real_members = [m for m in members if m in real_users]
            for i in range(len(real_members)):
                for j in range(i + 1, len(real_members)):
                    u1, u2 = real_members[i], real_members[j]

                    # 检查是否已有边
                    if KG.has_edge(f"U_{u1}", f"U_{u2}"):
                        # 添加组合共现属性 - 将列表转换为字符串
                        existing_groups = KG[f"U_{u1}"][f"U_{u2}"].get("co_occur_in_groups", "")
                        if existing_groups:
                            new_groups = existing_groups + "," + group_id
                        else:
                            new_groups = group_id
                        KG[f"U_{u1}"][f"U_{u2}"]["co_occur_in_groups"] = new_groups
                    else:
                        # 创建新的共现边 - 使用字符串而不是列表
                        KG.add_edge(f"U_{u1}", f"U_{u2}",
                                    rel="co_occurrence",
                                    weight=1.0,
                                    co_occur_in_groups=group_id,  # 单个组ID
                                    source="group_co_occurrence")

        logger.info(f"知识图谱构建完成: {KG.number_of_nodes()} 节点, {KG.number_of_edges()} 边")
        logger.info(f"用户节点: {[n for n, d in KG.nodes(data=True) if d.get('type') == 'user']}")
        logger.info(f"组合节点: {[n for n, d in KG.nodes(data=True) if d.get('type') == 'group']}")

        return KG

    except Exception:
        logger.exception("build_knowledge_graph 出错，返回空 KG")
        return nx.Graph()


# ========== 保存KG（graphml/gexf/csv/pkl + PNG）==========
# 修改 save_kg 函数，处理序列化问题
def save_kg(KG, out_prefix):
    """
    out_prefix 可以是文件前缀或目录：
      - 若为目录，则在该目录下写入 knowledge_graph.* 文件
      - 同时生成 viz/knowledge_graph.png
    """
    try:
        if os.path.isdir(out_prefix):
            base_dir = out_prefix
        else:
            base_dir = os.path.dirname(out_prefix)
            if base_dir == "":
                base_dir = "."
        os.makedirs(base_dir, exist_ok=True)

        # 创建副本以避免修改原始图
        KG_for_export = KG.copy()

        # 清理属性，确保可以被 GraphML 和 GEXF 序列化
        for node, data in KG_for_export.nodes(data=True):
            for key, value in list(data.items()):
                if isinstance(value, (list, dict, set)):
                    # 转换为字符串
                    data[key] = str(value)

        for u, v, data in KG_for_export.edges(data=True):
            for key, value in list(data.items()):
                if isinstance(value, (list, dict, set)):
                    # 转换为字符串
                    data[key] = str(value)

        graphml = os.path.join(base_dir, "knowledge_graph.graphml")
        gexf = os.path.join(base_dir, "knowledge_graph.gexf")
        nodes_csv = os.path.join(base_dir, "knowledge_graph_nodes.csv")
        edges_csv = os.path.join(base_dir, "knowledge_graph_edges.csv")
        pkl = os.path.join(base_dir, "knowledge_graph.pkl")

        try:
            nx.write_graphml(KG_for_export, graphml)
            logger.info(f"保存 graphml: {graphml}")
        except Exception as e:
            logger.error(f"写 knowledge_graph.graphml 失败: {e}")

        try:
            nx.write_gexf(KG_for_export, gexf)
            logger.info(f"保存 gexf: {gexf}")
        except Exception as e:
            logger.error(f"写 knowledge_graph.gexf 失败: {e}")

        try:
            with open(pkl, "wb") as f:
                pickle.dump(KG, f)  # 保存原始图到pkl
            logger.info(f"保存 pkl: {pkl}")
        except Exception as e:
            logger.error(f"写 knowledge_graph.pkl 失败: {e}")

        # nodes/edges csv
        try:
            nodes = []
            for n, d in KG.nodes(data=True):
                row = {"node": n}
                row.update({k: (str(v) if isinstance(v, (list, dict, set)) else v)
                            for k, v in d.items()})
                nodes.append(row)
            pd.DataFrame(nodes).to_csv(nodes_csv, index=False, encoding='utf-8-sig')
            logger.info(f"保存节点CSV: {nodes_csv}, {len(nodes)} 个节点")
        except Exception as e:
            logger.error(f"写 knowledge_graph_nodes.csv 失败: {e}")

        try:
            edges = []
            for u, v, d in KG.edges(data=True):
                row = {"u": u, "v": v}
                row.update({k: (str(v) if isinstance(v, (list, dict, set)) else v)
                            for k, v in d.items()})
                edges.append(row)
            pd.DataFrame(edges).to_csv(edges_csv, index=False, encoding='utf-8-sig')
            logger.info(f"保存边CSV: {edges_csv}, {len(edges)} 条边")
        except Exception as e:
            logger.error(f"写 knowledge_graph_edges.csv 失败: {e}")

        try:
            viz_dir = os.path.join(base_dir, "viz")
            os.makedirs(viz_dir, exist_ok=True)
            png_path = os.path.join(viz_dir, "knowledge_graph.png")
            _save_kg_png(KG, png_path)
            logger.info(f"保存知识图谱 PNG: {png_path}")
        except Exception as e:
            logger.error(f"生成 KG PNG 失败: {e}")

        logger.info(f"知识图谱已保存到目录: {base_dir}")
        logger.info(f"文件列表: ['{graphml}','{gexf}','{pkl}','{nodes_csv}','{edges_csv}']")

        return True
    except Exception as e:
        logger.error(f"save_kg 出错: {e}")
        return False


def _save_kg_png(KG, out_path, figsize=(12, 10), seed=42):
    """
    可视化知识图谱，区分不同类型的节点
    """
    try:
        plt.figure(figsize=figsize)

        # 准备子图（如果节点太多，只显示重要节点）
        important_nodes = []
        node_colors = []
        node_sizes = []
        node_labels = {}

        # 定义节点颜色和大小
        node_type_config = {
            "user": {"color": "blue", "size": 800, "label_prefix": "U_"},
            "group": {"color": "green", "size": 600, "label_prefix": "G_"},
            "poi": {"color": "red", "size": 400, "label_prefix": "POI_"},
            "cluster": {"color": "orange", "size": 300, "label_prefix": "C_"},
            "entropy": {"color": "purple", "size": 200, "label_prefix": "Entropy_"}
        }

        # 收集节点
        for n, d in KG.nodes(data=True):
            node_type = d.get("type", "")
            if node_type in node_type_config:
                important_nodes.append(n)
                config = node_type_config[node_type]
                node_colors.append(config["color"])
                node_sizes.append(config["size"])

                # 简化标签
                if node_type == "user":
                    node_labels[n] = d.get("id", n.replace("U_", ""))
                elif node_type == "group":
                    node_labels[n] = d.get("id", n.replace("G_", ""))
                else:
                    node_labels[n] = n.replace(f"{config['label_prefix']}", "")[:8]

        # 如果重要节点太少，添加更多节点
        if len(important_nodes) < 10:
            # 添加一些POI或cluster节点
            for n, d in KG.nodes(data=True):
                if n not in important_nodes:
                    important_nodes.append(n)
                    node_colors.append("gray")
                    node_sizes.append(100)
                    node_labels[n] = n[:8]

        # 创建子图
        subG = KG.subgraph(important_nodes).copy()

        # 布局
        pos = nx.spring_layout(subG, seed=seed, k=2.0, iterations=50)

        # 绘制节点
        nx.draw_networkx_nodes(subG, pos,
                               nodelist=important_nodes,
                               node_color=node_colors,
                               node_size=node_sizes,
                               alpha=0.8)

        # 绘制边
        edge_weights = [subG[u][v].get("weight", 0.5) for u, v in subG.edges()]
        if len(edge_weights) > 0:
            w = np.array(edge_weights, dtype=float)
            w_norm = (w / (w.max() + 1e-12)) * 3.0 + 0.5
        else:
            w_norm = 0.5

        nx.draw_networkx_edges(subG, pos, width=w_norm, alpha=0.6, edge_color='gray')

        # 绘制标签
        nx.draw_networkx_labels(subG, pos, labels=node_labels, font_size=8, font_weight="bold")

        # 添加图例（使用英文）
        legend_elements = []
        legend_texts = {
            "user": "User",
            "group": "Group",
            "poi": "POI",
            "cluster": "Cluster",
            "entropy": "Entropy"
        }

        for node_type, config in node_type_config.items():
            legend_elements.append(plt.Line2D([0], [0],
                                              marker='o',
                                              color='w',
                                              label=legend_texts.get(node_type, node_type),
                                              markerfacecolor=config["color"],
                                              markersize=8))

        plt.legend(handles=legend_elements, loc='upper left')
        plt.title("Knowledge Graph (User IDs: 1,2,3,4)", fontsize=14)
        plt.axis("off")
        plt.tight_layout()

        # 保存图像
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()

        return out_path
    except Exception:
        logger.exception("保存 KG PNG 失败")
        return None


# ========== 通过 KG 计算相似度（简单启发式） ==========
def compute_kg_similarity(KG):
    """
    为 interaction_graph 的每一对用户计算基于 KG 的相似度 score
    只计算真实用户（1,2,3,4）间的相似度
    """
    sim = {}
    try:
        # 只考虑用户节点
        user_nodes = [n for n, d in KG.nodes(data=True)
                      if d.get("type") == "user" and d.get("is_real_user", False)]

        # 构建用户ID列表
        user_ids = [d.get("id") for n, d in KG.nodes(data=True)
                    if d.get("type") == "user" and d.get("is_real_user", False)]

        # 收集信息
        poi_neighbors = defaultdict(set)  # 用户 -> 访问的POI集合
        cluster_neighbors = defaultdict(set)  # 用户 -> 访问的聚类集合

        for n, d in KG.nodes(data=True):
            if d.get("type") == "poi":
                for nb in KG.neighbors(n):
                    if KG.nodes[nb].get("type") == "user":
                        poi_neighbors[nb].add(n)

            if d.get("type") == "cluster":
                for nb in KG.neighbors(n):
                    if KG.nodes[nb].get("type") == "user":
                        cluster_neighbors[nb].add(n)

        # 计算每对用户的相似度
        for i in range(len(user_nodes)):
            for j in range(i + 1, len(user_nodes)):
                u = user_nodes[i]
                v = user_nodes[j]
                u_id = KG.nodes[u].get("id", "")
                v_id = KG.nodes[v].get("id", "")

                score = 0.0

                # 1. 共同访问的POI
                u_pois = poi_neighbors.get(u, set())
                v_pois = poi_neighbors.get(v, set())
                if u_pois and v_pois:
                    inter = len(u_pois & v_pois)
                    union = len(u_pois | v_pois)
                    if union > 0:
                        score += 2.0 * (inter / union)

                # 2. 共同访问的聚类
                u_clusters = cluster_neighbors.get(u, set())
                v_clusters = cluster_neighbors.get(v, set())
                if u_clusters and v_clusters:
                    inter_cluster = len(u_clusters & v_clusters)
                    union_cluster = len(u_clusters | v_clusters)
                    if union_cluster > 0:
                        score += 1.5 * (inter_cluster / union_cluster)

                # 3. 直接关系（social/interaction）
                if KG.has_edge(u, v):
                    rel = KG[u][v].get("rel", "")
                    w = float(KG[u][v].get("weight", 1.0))
                    if rel in ("social", "interaction", "social_and_interaction"):
                        score += w * 0.8

                # 4. 共同参与的组
                # 查找用户参与的组
                u_groups = [n for n in KG.neighbors(u) if KG.nodes[n].get("type") == "group"]
                v_groups = [n for n in KG.neighbors(v) if KG.nodes[n].get("type") == "group"]
                common_groups = set(u_groups) & set(v_groups)
                if common_groups:
                    score += len(common_groups) * 1.2

                # 存储相似度
                sim[(u_id, v_id)] = float(score)
                sim[(v_id, u_id)] = float(score)

        return sim
    except Exception:
        logger.exception("compute_kg_similarity 出错")
        return {}


# ========== 导出KG的节点/边表 ==========
def export_kg_tables(KG, out_dir):
    """
    导出KG的节点和边表到CSV
    """
    os.makedirs(out_dir, exist_ok=True)
    nodes_csv = os.path.join(out_dir, "knowledge_graph_nodes.csv")
    edges_csv = os.path.join(out_dir, "knowledge_graph_edges.csv")

    try:
        nodes = []
        for n, d in KG.nodes(data=True):
            row = {"node": n}
            row.update({k: v for k, v in d.items()})
            nodes.append(row)
        pd.DataFrame(nodes).to_csv(nodes_csv, index=False, encoding='utf-8-sig')
        logger.info(f"导出节点表: {nodes_csv}, {len(nodes)} 行")
    except Exception:
        logger.exception("导出 KG nodes csv 失败")

    try:
        edges = []
        for u, v, d in KG.edges(data=True):
            row = {"u": u, "v": v}
            row.update({k: v for k, v in d.items()})
            edges.append(row)
        pd.DataFrame(edges).to_csv(edges_csv, index=False, encoding='utf-8-sig')
        logger.info(f"导出边表: {edges_csv}, {len(edges)} 行")
    except Exception:
        logger.exception("导出 KG edges csv 失败")

    return nodes_csv, edges_csv

def compute_event_entropy(social_df):
    if social_df is None or social_df.empty:
        return {}
    entropy_dict = {}
    for uid, group in social_df.groupby("user_id"):
        persons = []
        for s in group["social"]:
            persons.extend([p for p in str(s).split(",") if p.strip() != ""])
        total = len(persons)
        if total == 0:
            entropy_dict[uid] = 0.0
            continue
        freq = pd.Series(persons).value_counts()
        p = freq / total
        E = -(p * np.log(p + 1e-9)).sum()
        entropy_dict[uid] = float(E)
    return entropy_dict

def build_and_save_knowledge_graph(stays_with_poi, social_graph, social_df, outputs_ts_dir, logger):
    """构建并保存知识图谱（使用外部模块 kg_builder 若可用）"""
    try:
        entropy_dict = compute_event_entropy(social_df)
        try:
            KG = build_knowledge_graph(stays_with_poi, social_graph, entropy_dict)
            # save via kg_builder.save_kg if exists
            try:
                save_kg(KG, os.path.join(outputs_ts_dir, "social_analysis", "knowledge_graph"))
            except Exception:
                # fallback to pickle
                kg_path = os.path.join(outputs_ts_dir, "social_analysis", "knowledge_graph.pkl")
                with open(kg_path, 'wb') as f:
                    pickle.dump(KG, f, protocol=pickle.HIGHEST_PROTOCOL)
                logger.info(f"知识图谱已保存: {kg_path}")
            logger.info("知识图谱已通过 kg_builder 构建并保存")
            return KG
        except Exception:
            logger.exception("通过 kg_builder 构建 KG 失败，尝试内置构建函数")
        # fallback 内置
        KG = build_knowledge_graph(stays_with_poi, social_graph, entropy_dict)
        kg_path = os.path.join(outputs_ts_dir, "social_analysis", "knowledge_graph.pkl")
        with open(kg_path, 'wb') as f:
            pickle.dump(KG, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"知识图谱已保存 (内置): {kg_path}")
        return KG
    except Exception:
        logger.exception("构建/保存知识图谱失败")
        return None
