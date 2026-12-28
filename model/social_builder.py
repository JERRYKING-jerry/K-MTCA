# model/social_builder.py
"""
Map stay points to POIs and build per-user-per-day POI sequences.
包含稳健读取 POI、映射、序列化与映射统计

新增辅助：
 - normalize_stays(stays_df) : 保证停留点有标准字段（person_id/user_id, lat, lon, st, en, st_date/en_date）
"""
import os
import json
import math
import numpy as np
import pandas as pd
from typing import Tuple, Dict
from utils import save_and_visualize_social_graph
from collections import Counter, defaultdict
import networkx as nx
import pickle

# haversine (meters)
def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*(math.sin(dlambda/2.0)**2)
    return 2 * R * math.asin(math.sqrt(a))

# ------------- 稳健读取 POI 的辅助（可被 poi_gcn.py 共用，但在此也提供） -------------
import csv
def detect_delimiter_by_sniffer(path, sample_bytes=4096):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        sample = f.read(sample_bytes)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=[',','\t',';','|'])
        return dialect.delimiter
    except Exception:
        return ','

def read_poi_robust_local(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        raise FileNotFoundError(filepath)
    sep = detect_delimiter_by_sniffer(filepath)
    try:
        df = pd.read_csv(filepath, sep=sep, engine='python', header=0, encoding='utf-8')
    except Exception:
        try:
            df = pd.read_csv(filepath, sep=None, engine='python', header=0, encoding='utf-8')
        except Exception:
            df = pd.read_csv(filepath, delim_whitespace=True, header=None, engine='python', encoding='utf-8')

    cols_map = {}
    for c in df.columns:
        lc = str(c).lower()
        if 'lat' in lc or 'latitude' in lc:
            cols_map[c] = 'lat'
        elif 'lon' in lc or 'lng' in lc or 'longitude' in lc:
            cols_map[c] = 'lon'
        elif 'poi' in lc or (lc == 'id') or ('index'==lc):
            cols_map[c] = 'poi_id'
        elif 'name' in lc or 'label' in lc:
            cols_map[c] = 'name'
    df = df.rename(columns=cols_map)

    # try infer first two numeric cols as lat/lon if not found
    if 'lat' not in df.columns or 'lon' not in df.columns:
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if len(numeric_cols) >= 2:
            a,b = numeric_cols[0], numeric_cols[1]
            a_min,a_max = df[a].min(), df[a].max()
            b_min,b_max = df[b].min(), df[b].max()
            if -90 <= a_min <= 90 and -90 <= a_max <= 90 and (-180 <= b_min <= 180 and -180 <= b_max <= 180):
                df = df.rename(columns={a:'lat', b:'lon'})
            elif -90 <= b_min <= 90 and -90 <= b_max <= 90 and (-180 <= a_min <= 180 and -180 <= a_max <= 180):
                df = df.rename(columns={b:'lat', a:'lon'})

    if 'poi_id' not in df.columns:
        df = df.reset_index().rename(columns={'index':'poi_id'})
    df['poi_id'] = df['poi_id'].astype(str)
    if 'lat' in df.columns:
        df['lat'] = pd.to_numeric(df['lat'], errors='coerce')
    else:
        df['lat'] = np.nan
    if 'lon' in df.columns:
        df['lon'] = pd.to_numeric(df['lon'], errors='coerce')
    else:
        df['lon'] = np.nan

    # if lat mean abnormal, try swap
    try:
        if not df['lat'].isna().all() and df['lat'].mean() > 90 and (not df['lon'].isna().all()) and (-90 < df['lon'].mean() < 90):
            tmp = df['lat'].copy()
            df['lat'] = df['lon']
            df['lon'] = tmp
    except Exception:
        pass

    return df.reset_index(drop=True)


# -------------------------
# 新增：标准化停留点表（确保列名与类型）
# -------------------------
def normalize_stays(stays_df: pd.DataFrame) -> pd.DataFrame:
    """
    确保 stays_df 至少包含下面字段（并进行合理转化）：
      person_id (str) | user_id | lat | lon | st (timestamp秒)| en (timestamp秒) | st_date / en_date (datetime)
    返回 copy
    """
    if stays_df is None:
        return pd.DataFrame()

    s = stays_df.copy()
    # if user_id exists but person_id missing, keep user_id as person_id
    if 'person_id' not in s.columns and 'user_id' in s.columns:
        s['person_id'] = s['user_id'].astype(str)
    elif 'person_id' in s.columns:
        s['person_id'] = s['person_id'].astype(str)
    else:
        # create person_id from index
        s = s.reset_index().rename(columns={'index': 'person_id'})
        s['person_id'] = s['person_id'].astype(str)

    # lat/lon numeric
    if 'lat' in s.columns:
        s['lat'] = pd.to_numeric(s['lat'], errors='coerce')
    else:
        s['lat'] = np.nan
    if 'lon' in s.columns:
        s['lon'] = pd.to_numeric(s['lon'], errors='coerce')
    else:
        s['lon'] = np.nan

    # time fields
    if 'st' in s.columns:
        try:
            s['st'] = pd.to_numeric(s['st'], errors='coerce')
            s['st_date'] = pd.to_datetime(s['st'], unit='s', errors='coerce')
        except Exception:
            s['st_date'] = pd.to_datetime(s.get('st_date', s.get('start_time', None)), errors='coerce')
    else:
        s['st_date'] = pd.to_datetime(s.get('st_date', s.get('start_time', None)), errors='coerce')

    if 'en' in s.columns:
        try:
            s['en'] = pd.to_numeric(s['en'], errors='coerce')
            s['en_date'] = pd.to_datetime(s['en'], unit='s', errors='coerce')
        except Exception:
            s['en_date'] = pd.to_datetime(s.get('en_date', s.get('end_time', None)), errors='coerce')
    else:
        s['en_date'] = pd.to_datetime(s.get('en_date', s.get('end_time', None)), errors='coerce')

    # dura
    if 'dura' not in s.columns:
        try:
            s['dura'] = (s['en_date'] - s['st_date']).dt.total_seconds().fillna(0.0)
        except Exception:
            s['dura'] = 0.0
    else:
        s['dura'] = pd.to_numeric(s['dura'], errors='coerce').fillna(0.0)

    return s


# -------------------------
# 映射函数（核心）
# -------------------------
def map_stays_to_poi(stays_df: pd.DataFrame,
                    poi_df: pd.DataFrame,
                    radius_m: float = 200.0,
                    force_choose_nearest: bool = False) -> pd.DataFrame:
    """
    Map each stay to nearest POI within radius_m.
    Returns copy of stays_df with 'poi_id' and 'poi_distance_m' columns.
    """
    if stays_df is None or stays_df.empty:
        return stays_df
    s = stays_df.copy().reset_index(drop=True)

    if poi_df is None or poi_df.empty:
        s['poi_id'] = None
        s['poi_distance_m'] = np.nan
        return s

    # ensure poi_df has numeric lat/lon and poi_id
    if 'lat' not in poi_df.columns or 'lon' not in poi_df.columns:
        raise ValueError("poi_df must contain 'lat' and 'lon' columns")
    poi_df_local = poi_df.reset_index(drop=True).copy()
    poi_df_local['lat'] = pd.to_numeric(poi_df_local['lat'], errors='coerce')
    poi_df_local['lon'] = pd.to_numeric(poi_df_local['lon'], errors='coerce')
    poi_coords = poi_df_local[['lat','lon']].values.astype(float)

    mapped_ids = []
    mapped_dists = []

    for i, row in s.iterrows():
        try:
            lat = float(row['lat']); lon = float(row['lon'])
        except Exception:
            mapped_ids.append(None)
            mapped_dists.append(np.nan)
            continue

        if poi_coords.shape[0] == 0:
            mapped_ids.append(None)
            mapped_dists.append(np.nan)
            continue

        dists = np.array([haversine_m(lat, lon, float(poi_coords[j,0]), float(poi_coords[j,1])) if (not np.isnan(poi_coords[j,0]) and not np.isnan(poi_coords[j,1])) else np.inf for j in range(poi_coords.shape[0])])
        min_idx = int(dists.argmin())
        min_dist = float(dists[min_idx]) if dists[min_idx] != np.inf else np.nan

        if (not np.isnan(min_dist)) and min_dist <= float(radius_m):
            mapped_ids.append(str(poi_df_local.at[min_idx, 'poi_id']))
            mapped_dists.append(min_dist)
        else:
            if force_choose_nearest:
                mapped_ids.append(str(poi_df_local.at[min_idx, 'poi_id']))
                mapped_dists.append(min_dist)
            else:
                mapped_ids.append(None)
                mapped_dists.append(min_dist)

    s['poi_id'] = mapped_ids
    s['poi_distance_m'] = mapped_dists
    return s


def mapping_stats(stays_mapped: pd.DataFrame) -> Dict[str,float]:
    if stays_mapped is None or stays_mapped.empty:
        return {}
    stats = {}
    if 'poi_distance_m' in stays_mapped.columns:
        d = stays_mapped['poi_distance_m'].dropna()
        stats['mapped_rate'] = 1.0 - pd.isna(stays_mapped['poi_id']).mean()
        if len(d) > 0:
            stats['dist_min'] = float(d.min())
            stats['dist_25'] = float(d.quantile(0.25))
            stats['dist_median'] = float(d.median())
            stats['dist_75'] = float(d.quantile(0.75))
            stats['dist_max'] = float(d.max())
    else:
        stats['mapped_rate'] = 1.0 - pd.isna(stays_mapped['poi_id']).mean()
    return stats


def build_user_day_sequences(stays_with_poi: pd.DataFrame,
                             out_path: str = "data/social_sequences_poi_gcn.csv") -> pd.DataFrame:
    if stays_with_poi is None or stays_with_poi.empty:
        empty = pd.DataFrame(columns=['user_id','date','poi_seq','emo_seq','time_seq'])
        empty.to_csv(out_path, index=False, encoding='utf-8-sig')
        return empty

    df = stays_with_poi.copy()
    if 'person_id' in df.columns and 'user_id' not in df.columns:
        df['user_id'] = df['person_id'].astype(str)
    elif 'user_id' in df.columns:
        df['user_id'] = df['user_id'].astype(str)
    else:
        df['user_id'] = df.get('person_id', pd.Series([None]*len(df))).astype(str)

    if 'date' not in df.columns:
        if 'st_date' in df.columns:
            df['date'] = pd.to_datetime(df['st_date'], errors='coerce').dt.date
        else:
            df['date'] = pd.to_datetime(df['st'], unit='s', errors='coerce').dt.date

    records = []
    grouped = df.groupby(['user_id','date'])
    for (uid, date), g in grouped:
        g = g.sort_values('st').reset_index(drop=True)
        poi_seq = [p if (p is not None and str(p)!='nan') else None for p in g.get('poi_id', [None]*len(g))]
        emo_seq = [int(x) if (pd.notna(x) and str(x).strip()!='') else -1 for x in g.get('emo', [-1]*len(g))]
        time_seq = [float(x) for x in g.get('st', [0]*len(g))]
        records.append({
            'user_id': str(uid),
            'date': str(date),
            'poi_seq': json.dumps(poi_seq, ensure_ascii=False),
            'emo_seq': json.dumps(emo_seq),
            'time_seq': json.dumps(time_seq)
        })
    seq_df = pd.DataFrame(records, columns=['user_id','date','poi_seq','emo_seq','time_seq'])
    seq_df.to_csv(out_path, index=False, encoding='utf-8-sig')
    return seq_df


def generate_social_sequences_from_stays(stays_df: pd.DataFrame,
                                        poi_df: pd.DataFrame,
                                        poi_vectors: Dict[str, np.ndarray],
                                        radius_m: float = 200.0,
                                        seq_outpath: str = "data/social_sequences_poi_gcn.csv",
                                        stays_outpath: str = "data/stay_points.csv",
                                        outputs_dir: str = None,
                                        force_choose_nearest: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # 如果 poi_df 为空或 None，则尝试从默认文件读取
    try:
        stays_mapped = map_stays_to_poi(stays_df, poi_df, radius_m=radius_m, force_choose_nearest=force_choose_nearest)
    except Exception:
        try:
            poi_path = "data/POI_data.txt"
            poi_df_local = read_poi_robust_local(poi_path)
            stays_mapped = map_stays_to_poi(stays_df, poi_df_local, radius_m=radius_m, force_choose_nearest=force_choose_nearest)
            poi_df = poi_df_local
        except Exception:
            stays_mapped = stays_df.copy()
            stays_mapped['poi_id'] = None
            stays_mapped['poi_distance_m'] = np.nan

    # save mapped stays (overwrite single total file)
    try:
        stays_mapped.to_csv(stays_outpath, index=False, encoding='utf-8-sig')
    except Exception:
        pass

    # ensure date column
    df = stays_mapped.copy()
    if 'date' not in df.columns:
        if 'st_date' in df.columns:
            try:
                df['date'] = pd.to_datetime(df['st_date'], errors='coerce').dt.date
            except Exception:
                df['date'] = pd.to_datetime(df['st'], unit='s', errors='coerce').dt.date
        else:
            df['date'] = pd.to_datetime(df['st'], unit='s', errors='coerce').dt.date

    records = []
    if 'person_id' not in df.columns and 'user_id' in df.columns:
        df['person_id'] = df['user_id']

    grouped = df.groupby(['person_id','date'])
    for (uid, date), group in grouped:
        g = group.sort_values('st').reset_index(drop=True)
        Si_list = []
        for _, r in g.iterrows():
            lat = float(r['lat']) if pd.notna(r.get('lat')) else None
            lon = float(r['lon']) if pd.notna(r.get('lon')) else None
            Ci = [lat, lon] if (lat is not None and lon is not None) else None

            r_i = float(r['r']) if ('r' in r and pd.notna(r['r'])) else 0.0
            t_m = float(r['st']) if pd.notna(r.get('st')) else None
            t_n = float(r['en']) if pd.notna(r.get('en')) else None
            dura = float(r['dura']) if pd.notna(r.get('dura')) else None

            pid = r.get('poi_id') if 'poi_id' in r else None
            pid_str = (str(pid) if (pid is not None and str(pid) != 'nan') else None)
            pdist = float(r['poi_distance_m']) if ('poi_distance_m' in r and pd.notna(r['poi_distance_m'])) else None
            emo = int(r['emo']) if ('emo' in r and pd.notna(r['emo'])) else -1

            Si = {
                'C_i': Ci,
                'r_i': r_i,
                't_m': t_m,
                't_n': t_n,
                'dura': dura,
                'id': str(uid),
                'PA_i': pid_str,
                'poi_id': pid_str,
                'poi_distance_m': pdist,
                'emo': int(emo)
            }
            Si_list.append(Si)

        records.append({
            'user_id': str(uid),
            'date': str(date),
            'Si_list': json.dumps(Si_list, ensure_ascii=False)
        })

    seq_df = pd.DataFrame(records, columns=['user_id','date','Si_list'])
    try:
        seq_df.to_csv(seq_outpath, index=False, encoding='utf-8-sig')
    except Exception:
        pass

    # also, if outputs_dir provided, save into outputs_dir/social_analysis/
    if outputs_dir:
        try:
            out_dir = os.path.join(outputs_dir, "social_analysis")
            os.makedirs(out_dir, exist_ok=True)
            seq_df.to_csv(os.path.join(out_dir, os.path.basename(seq_outpath)), index=False, encoding='utf-8-sig')
            stays_mapped.to_csv(os.path.join(out_dir, os.path.basename(stays_outpath)), index=False, encoding='utf-8-sig')
        except Exception:
            pass

    return stays_mapped, seq_df

def save_social_graph(A_hat, poi_df, outputs_ts_dir, logger):
    """保存并可视化 social_graph"""
    if A_hat is not None:
        try:
            analysis_dir = os.path.join(outputs_ts_dir, "social_analysis")
            os.makedirs(analysis_dir, exist_ok=True)
            # 可调参数：weight_threshold 或 top_k_per_node
            G_poi_sim = save_and_visualize_social_graph(
                A_hat, poi_df, analysis_dir,
                weight_threshold=1e-4,
                top_k_per_node=None,
                logger=logger
            )
            return True
        except Exception:
            logger.exception("保存/可视化 social_graph 失败")
            return False
    else:
        logger.warning("A_hat 为空，跳过 social_graph 保存与可视化")
        return False

def generate_social_sequences(stay_df, poi_df, poi_vectors, outputs_ts_dir, logger):
    """生成社会序列"""
    try:
        stays_with_poi, seq_df = generate_social_sequences_from_stays(
            stay_df, poi_df, poi_vectors,
            radius_m=300.0,
            outputs_dir=outputs_ts_dir,
            force_choose_nearest=False  # 生产/语义严谨模式
        )
        logger.info(f"生成序列完成：seq 行数 = {len(seq_df)}；mapped stays = {len(stays_with_poi)}")

        # 打印映射成功率与写 mapping_stats
        try:
            stats = mapping_stats(stays_with_poi)
            mapped_rate = stats.get('mapped_rate', 0.0)
            logger.info(f"POI 映射成功率: {mapped_rate * 100:.2f}% (radius=300m)")

            analysis_dir = os.path.join(outputs_ts_dir, "social_analysis")
            os.makedirs(analysis_dir, exist_ok=True)
            with open(os.path.join(analysis_dir, "mapping_stats.json"), "w", encoding="utf-8") as f:
                json.dump(stats, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

        return stays_with_poi, seq_df
    except Exception as e:
        logger.exception(f"生成社会序列失败: {e}")
        return stay_df.copy(), pd.DataFrame(columns=['user_id', 'date', 'Si_list'])


def social_behavior_mining(seq_df, stays_with_poi, social_df, poi_df, outputs_ts_dir, logger):
    """社会行为特征抽取与模式挖掘"""
    try:
        trans_counter = Counter()
        poi_counter = Counter()

        for _, row in seq_df.iterrows():
            try:
                si_list = json.loads(row.get('Si_list', "[]"))
            except Exception:
                si_list = []
            poi_seq = []
            for si in si_list:
                pid = None
                if isinstance(si, dict):
                    pid = si.get('poi_id') or si.get('PA_i') or si.get('PAi') or si.get('PA_i'.lower())
                if pid is not None:
                    poi_counter[str(pid)] += 1
                poi_seq.append(pid)
            for i in range(len(poi_seq) - 1):
                a = poi_seq[i];
                b = poi_seq[i + 1]
                if a is None or b is None:
                    continue
                trans_counter[(str(a), str(b))] += 1

        top_pois = poi_counter.most_common(50)
        # 构建 transitions DataFrame
        trans_rows = []
        for (a, b), cnt in trans_counter.items():
            trans_rows.append({'from': a, 'to': b, 'count': int(cnt)})
        trans_df = pd.DataFrame(trans_rows).sort_values('count', ascending=False)

        # social_graph: 以停留点投影构建用户-用户图
        social_graph = build_social_graph_from_stays(stays_with_poi, social_df)

        # 社区发现
        try:
            import community as community_louvain
            part = community_louvain.best_partition(nx.Graph(social_graph))
            nx.set_node_attributes(social_graph, part, 'community')
            logger.info("使用 louvain 完成社区发现")
        except Exception:
            try:
                communities = nx.algorithms.community.greedy_modularity_communities(social_graph)
                comm_map = {}
                for i, c in enumerate(communities):
                    for n in c:
                        comm_map[n] = i
                nx.set_node_attributes(social_graph, comm_map, 'community')
                logger.info("使用 greedy_modularity_communities 完成社区发现")
            except Exception:
                logger.exception("社区发现失败（两种方法均不可用）")

        analysis_dir = outputs_ts_dir
        os.makedirs(analysis_dir, exist_ok=True)

        # 保存结果
        with open(os.path.join(analysis_dir, "top_pois.json"), "w", encoding="utf-8") as f:
            json.dump(top_pois, f, ensure_ascii=False, indent=2)

        trans_df.to_csv(os.path.join(analysis_dir, "poi_transitions.csv"), index=False, encoding='utf-8-sig')
        seq_df.to_csv(os.path.join(analysis_dir, "social_sequences_poi_gcn.csv"), index=False, encoding='utf-8-sig')

        # 保存图 - 使用 pickle 替代 nx.write_gpickle
        try:
            with open(os.path.join(analysis_dir, "social_graph_from_stays.pkl"), 'wb') as f:
                pickle.dump(social_graph, f, protocol=pickle.HIGHEST_PROTOCOL)
            nx.write_graphml(social_graph, os.path.join(analysis_dir, "social_graph_from_stays.graphml"))
        except Exception as e:
            logger.exception(f"保存 social_graph_from_stays 失败: {e}")

        # 保存 POI embeddings
        try:
            if (poi_df is not None) and (not poi_df.empty):
                poi_save = poi_df.copy()
                if 'emb_vec' in poi_save.columns:
                    poi_save['emb_json'] = poi_save['emb_vec'].apply(
                        lambda v: json.dumps([float(x) for x in v], ensure_ascii=False) if v is not None else "[]")
                poi_save.to_csv(os.path.join(analysis_dir, "poi_embeddings.csv"), index=False, encoding='utf-8-sig')
        except Exception:
            logger.exception("保存 poi_embeddings 失败")

        logger.info(f"社会行为挖掘完成，分析结果保存在: {analysis_dir}")

        return social_graph, trans_df, top_pois
    except Exception as e:
        logger.exception(f"社会行为模式挖掘失败: {e}")
        return None, None, None

def build_social_graph_from_stays(stay_df, social_df):
    G = nx.Graph()
    if stay_df is None or stay_df.shape[0] == 0:
        return G
    # 基于同一簇（cluster）上用户共现建立边（加权）
    if 'cluster' in stay_df.columns:
        for cluster_id, group in stay_df.groupby("cluster"):
            users = group["person_id"].unique()
            for i in range(len(users)):
                for j in range(i + 1, len(users)):
                    a, b = users[i], users[j]
                    if G.has_edge(a, b):
                        G[a][b]["weight"] += 1
                    else:
                        G.add_edge(a, b, weight=1)
    # 融合 social_df（如果存在 social 列）
    if social_df is not None and not social_df.empty and "social" in social_df.columns:
        for _, row in social_df.iterrows():
            uid = row.get("user_id")
            others = str(row.get("social", "")).split(',')
            for o in others:
                o = o.strip()
                if o == "":
                    continue
                try:
                    o_int = int(o)
                except Exception:
                    o_int = o
                if G.has_edge(uid, o_int):
                    G[uid][o_int]["weight"] += 1
                else:
                    G.add_edge(uid, o_int, weight=1)
    return G


# If module run directly, quick demo (requires POI and stays)
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stays", default="data/stay_points.csv")
    parser.add_argument("--poi", default="data/POI_data.txt")
    parser.add_argument("--radius", type=float, default=200.0)
    args = parser.parse_args()
    if not os.path.exists(args.stays):
        print("停留点文件不存在:", args.stays)
    else:
        stays = pd.read_csv(args.stays)
        poi_df = read_poi_robust_local(args.poi)
        stays_mapped, seq_df = generate_social_sequences_from_stays(stays, poi_df, {}, radius_m=args.radius)
        print("Mapped stays saved and sequences written to data/social_sequences_poi_gcn.csv")
