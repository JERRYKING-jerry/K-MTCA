# model/interaction_graph_builder.py
# ============================================================
# 构建交互社交图（基于 data/social.xlsx 的多人同地同时间共现记录）
# 改进点：
#  - 更稳健的 short_id -> long_user_id 映射（时空/持续/POI 混合成本）
#  - 时间重叠 + 位置熵加权共现评分
#  - networkx + matplotlib 静态可视化（PNG）与多格式导出
#  - 额外导出 person->user mapping 文件（person_to_user_map.json）
# ============================================================

import os
import logging
import math
import json
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import pickle

logger = logging.getLogger("EmotionDetect.interaction_graph")

# Optional: 优先使用 scipy 的 Hungarian（更优一对一分配）
try:
    from scipy.optimize import linear_sum_assignment
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

# ========== 辅助函数 ==========
def haversine_m(lat1, lon1, lat2, lon2):
    """haversine distance in meters"""
    R = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*(math.sin(dlambda/2.0)**2)
    return 2 * R * math.asin(math.sqrt(a))

def load_social_excel(path):
    """读取并标准化 social.xlsx，返回 dataframe（含 user_id/person_id, poi, start_time, end_time, dura, social 列等）"""
    df = pd.read_excel(path, engine="openpyxl")
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # 兼容列名
    if "person_id" in df.columns and "user_id" not in df.columns:
        df["user_id"] = df["person_id"]
    if "st" in df.columns:
        df["start_time"] = pd.to_datetime(df["st"], errors="coerce")
    if "en" in df.columns:
        df["end_time"] = pd.to_datetime(df["en"], errors="coerce")
    if "start_time" not in df.columns and "st_date" in df.columns:
        df["start_time"] = pd.to_datetime(df["st_date"], errors="coerce")
    if "end_time" not in df.columns and "en_date" in df.columns:
        df["end_time"] = pd.to_datetime(df["en_date"], errors="coerce")

    if "poi" not in df.columns:
        df["poi"] = df["labels"] if "labels" in df.columns else "unknown"
    if "social" not in df.columns:
        df["social"] = ""

    if "user_id" not in df.columns:
        raise ValueError("social.xlsx must contain user_id or person_id column")

    df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")
    df["end_time"] = pd.to_datetime(df["end_time"], errors="coerce")

    # 持续时间（秒）
    if "dura" not in df.columns:
        try:
            df["dura"] = (df["end_time"] - df["start_time"]).dt.total_seconds().fillna(0.0)
        except Exception:
            df["dura"] = 0.0
    else:
        df["dura"] = pd.to_numeric(df["dura"], errors="coerce").fillna(0.0)

    # 统一 user_id/person_id 为 str
    df["user_id"] = df["user_id"].astype(str)
    if "person_id" in df.columns:
        df["person_id"] = df["person_id"].astype(str)
    else:
        df["person_id"] = df["user_id"]

    return df

def _compute_location_entropy(social_df):
    """计算每个位置（poi）的 location entropy，用来惩罚热门地点"""
    ent = {}
    if social_df is None or social_df.empty:
        return ent
    for poi, g in social_df.groupby("poi"):
        users = g["user_id"].astype(str)
        cnt = users.value_counts()
        probs = cnt / cnt.sum()
        H = -(probs * np.log2(probs + 1e-12)).sum()
        ent[poi] = float(H)
    return ent

# ========== 映射（short person id -> long user id） ==========
def _centroid_by_person_in_social(social_df):
    """短 id（person_id）在 social_df 中的重心、样本数、总 dura"""
    res = {}
    if social_df is None or social_df.empty:
        return res
    for pid, g in social_df.groupby("person_id"):
        lat_mean = None; lon_mean = None
        try:
            lat_mean = float(g["lat"].astype(float).mean())
            lon_mean = float(g["lon"].astype(float).mean())
        except Exception:
            lat_mean = None; lon_mean = None
        res[str(pid)] = {"lat": lat_mean, "lon": lon_mean, "count": int(len(g)), "dura": float(g["dura"].sum())}
    return res

def _centroid_by_user_from_stays(stay_df):
    """long user 在停留点表的重心、样本数、总 dura（person_id 列假定为 long user id）"""
    res = {}
    if stay_df is None or stay_df.empty:
        return res
    for uid, g in stay_df.groupby("person_id"):
        lat_mean = None; lon_mean = None
        try:
            lat_mean = float(g["lat"].astype(float).mean())
            lon_mean = float(g["lon"].astype(float).mean())
        except Exception:
            lat_mean = None; lon_mean = None
        res[str(uid)] = {"lat": lat_mean, "lon": lon_mean, "count": int(len(g)), "dura": float(g.get("dura", pd.Series([0]*len(g))).sum())}
    return res

def _poi_profile_by_person(social_df):
    prof = {}
    if social_df is None or social_df.empty:
        return prof
    for pid, g in social_df.groupby("person_id"):
        cnt = g["poi"].astype(str).value_counts().to_dict()
        prof[str(pid)] = {str(k): int(v) for k, v in cnt.items()}
    return prof

def _poi_profile_by_user_from_stays(stay_df):
    prof = {}
    if stay_df is None or stay_df.empty:
        return prof
    col = None
    for c in ['PA_i','poi_id','PAi','PA_i']:
        if c in stay_df.columns:
            col = c
            break
    if col is None:
        return prof
    for uid, g in stay_df.groupby("person_id"):
        cnt = g[col].astype(str).value_counts().to_dict()
        prof[str(uid)] = {str(k): int(v) for k, v in cnt.items()}
    return prof

def _jaccard_dict(a, b):
    if (not a) and (not b):
        return 0.0
    set_a = set(a.keys()) if a else set()
    set_b = set(b.keys()) if b else set()
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return float(inter) / union if union > 0 else 0.0

def infer_person_to_user_mapping(social_df, stay_df, max_distance_m=800.0, w_dist=0.6, w_time=0.25, w_poi=0.15):
    """
    稳健的一对一映射：
      - 输入 social_df（短 id）和停留点表 stay_df（长 id）
      - 返回 mapping: short_person_id(str) -> long_user_id(str) or None
    """
    mapping = {}
    try:
        if social_df is None or social_df.empty or stay_df is None or stay_df.empty:
            return mapping

        # centroid / profiles / intervals
        short_cent = _centroid_by_person_in_social(social_df)
        long_cent = _centroid_by_user_from_stays(stay_df)
        short_poi = _poi_profile_by_person(social_df)
        long_poi = _poi_profile_by_user_from_stays(stay_df)

        short_ids = list(short_cent.keys())
        long_ids = list(long_cent.keys())
        if len(short_ids) == 0 or len(long_ids) == 0:
            return mapping

        # build intervals (person_id/long user) for time overlap
        def _intervals_from_df(df, key_col):
            d = defaultdict(list)
            for _, r in df.iterrows():
                key = str(r.get(key_col))
                st = r.get("start_time"); en = r.get("end_time")
                if pd.isna(st) or pd.isna(en):
                    continue
                try:
                    d[key].append((pd.to_datetime(st), pd.to_datetime(en)))
                except Exception:
                    continue
            return d

        short_intervals = _intervals_from_df(social_df, "person_id")
        long_intervals = _intervals_from_df(stay_df, "person_id")

        def _time_overlap_ratio(short_ints, long_ints):
            if (not short_ints) or (not long_ints):
                return 0.0
            overlap_total = 0.0; short_total = 0.0
            for (s0, e0) in short_ints:
                dur0 = max((e0 - s0).total_seconds(), 0.0)
                short_total += dur0
                for (s1, e1) in long_ints:
                    start = max(s0, s1); end = min(e0, e1)
                    if end > start:
                        overlap_total += (end - start).total_seconds()
            if short_total <= 0:
                return 0.0
            return min(1.0, overlap_total / short_total)

        # build cost matrix short x long
        n = len(short_ids); m = len(long_ids)
        cost = np.zeros((n, m), dtype=float)
        for i, s in enumerate(short_ids):
            s_lat = short_cent[s]["lat"]; s_lon = short_cent[s]["lon"]
            for j, L in enumerate(long_ids):
                l_lat = long_cent[L]["lat"]; l_lon = long_cent[L]["lon"]
                # distance term
                if (s_lat is None or s_lon is None or l_lat is None or l_lon is None):
                    dist_m = max_distance_m
                else:
                    dist_m = haversine_m(s_lat, s_lon, l_lat, l_lon)
                dist_term = min(dist_m, max_distance_m) / float(max_distance_m)
                # time term
                t_ratio = _time_overlap_ratio(short_intervals.get(s, []), long_intervals.get(L, []))
                time_term = 1.0 - t_ratio
                # poi term
                pj = _jaccard_dict(short_poi.get(s, {}), long_poi.get(L, {}))
                poi_term = 1.0 - pj
                c = float(w_dist * dist_term + w_time * time_term + w_poi * poi_term)
                cost[i, j] = c

        # Hungarian if available (pad to square)
        if _HAS_SCIPY:
            try:
                k = max(n, m)
                big = float(cost.max() + 10.0) if cost.size > 0 else 1e6
                C = np.full((k, k), big, dtype=float)
                C[:n, :m] = cost
                row_idx, col_idx = linear_sum_assignment(C)
                for ri, ci in zip(row_idx, col_idx):
                    if ri < n and ci < m:
                        s = short_ids[int(ri)]; L = long_ids[int(ci)]
                        # 最终基于距离门槛设定低置信映射为 None
                        s_lat = short_cent[s]["lat"]; s_lon = short_cent[s]["lon"]
                        l_lat = long_cent[L]["lat"]; l_lon = long_cent[L]["lon"]
                        real_dist = haversine_m(s_lat, s_lon, l_lat, l_lon) if (s_lat is not None and l_lat is not None) else max_distance_m*2
                        mapping[s] = L if real_dist <= max_distance_m * 1.5 else None
                # done
                return mapping
            except Exception:
                logger.exception("Hungarian 映射失败，回退到贪心策略")

        # 贪心回退：按 short 的样本量从大到小挑选 best available long
        short_counts = {s: short_cent[s].get("count", 0) for s in short_ids}
        order = sorted(short_ids, key=lambda x: -short_counts.get(x, 0))
        avail = set(long_ids)
        idx_map = {s: i for i, s in enumerate(short_ids)}
        for s in order:
            best_j = None; best_cost = float("inf")
            i = idx_map[s]
            for j, L in enumerate(long_ids):
                if L not in avail:
                    continue
                if cost[i, j] < best_cost:
                    best_cost = float(cost[i, j]); best_j = j
            if best_j is not None:
                chosen = long_ids[best_j]
                mapping[s] = chosen if best_cost <= 1.0 else None
                if mapping[s] is not None:
                    avail.remove(chosen)
            else:
                mapping[s] = None

        return mapping
    except Exception:
        logger.exception("infer_person_to_user_mapping 出错")
        return mapping

# ========== 计算 pairwise interactions（基于 social.xlsx） ==========
def compute_pairwise_interactions(social_df, time_overlap_seconds=3600):
    """
    基于时间+地点共现构建 pairwise 权重（短 id 或已映射到 long id 均可）
    算法：
      - 按 poi + date 分组
      - 对每一组，计算两人时间重叠并产生分数
      - 基于位置熵对热门地点打折
    返回 Counter((u,v) -> score)
    """
    pair_counter = Counter()
    if social_df is None or social_df.empty:
        return pair_counter

    df = social_df.copy()
    df["date"] = pd.to_datetime(df["start_time"], errors="coerce").dt.date
    loc_entropy = _compute_location_entropy(df)

    for (poi, date), group in df.groupby(["poi", "date"]):
        rows = group.sort_values("start_time").to_dict("records")
        n = len(rows)
        for i in range(n):
            ui = str(rows[i]["user_id"])
            si = rows[i].get("start_time"); ei = rows[i].get("end_time")
            di = float(rows[i].get("dura", 0.0) or 0.0)
            for j in range(i+1, n):
                uj = str(rows[j]["user_id"])
                sj = rows[j].get("start_time"); ej = rows[j].get("end_time")
                dj = float(rows[j].get("dura", 0.0) or 0.0)
                if ui == uj:
                    continue
                try:
                    start_max = max(si, sj)
                    end_min = min(ei, ej)
                    overlap = (end_min - start_max).total_seconds() if (pd.notna(start_max) and pd.notna(end_min)) else 0.0
                except Exception:
                    overlap = 0.0
                score = 0.0
                if overlap > 0:
                    base = overlap / (max(di, dj, 1.0) + 1e-9)
                    time_bonus = math.log1p(min(di, dj))
                    score = float(1.0 * base + 0.5 * time_bonus + 0.2)
                else:
                    gap = None
                    try:
                        if ei is not pd.NaT and sj is not pd.NaT:
                            gap = (sj - ei).total_seconds()
                        elif ej is not pd.NaT and si is not pd.NaT:
                            gap = (si - ej).total_seconds()
                    except Exception:
                        gap = None
                    if gap is not None and abs(gap) <= time_overlap_seconds:
                        score = 0.1
                loc_h = float(loc_entropy.get(poi, 0.0))
                score = score * math.exp(-loc_h)
                if score > 0:
                    pair_counter[(ui, uj)] += score
                    pair_counter[(uj, ui)] += score
    return pair_counter

def compute_user_entropy(social_df):
    """基于 social 列计算用户社交多样性熵"""
    entropy_dict = {}
    if social_df is None or social_df.empty:
        return entropy_dict
    for uid, group in social_df.groupby("user_id"):
        events = []
        for s in group["social"].astype(str):
            persons = [x for x in s.replace(",", " ").split() if x.strip() != ""]
            events.extend(persons)
        if len(events) == 0:
            entropy_dict[str(uid)] = 0.0
            continue
        cnt = Counter(events)
        probs = np.array(list(cnt.values()), dtype=float) / len(events)
        entropy = -np.sum(probs * np.log2(probs + 1e-12))
        entropy_dict[str(uid)] = float(entropy)
    return entropy_dict

# ========== 构建交互图（稀疏化 top_k） ==========
def build_interaction_graph(social_df, stay_df=None, top_k=10, infer_map=True, output_dir=None):
    """
    social_df: 来自 data/social.xlsx（person_id, user_id, poi, start_time, end_time, dura, social...）
    stay_df: 停留点表（可选，用于短->长 id 映射）
    top_k: 每个节点保留 top_k 邻居（稀疏化）
    infer_map: 是否尝试 infer person->user mapping 并用 long ids 替换 short ids
    output_dir: 输出目录（可选，如果提供则映射文件保存到此目录）

    返回 networkx.Graph（节点 id 为 user id / long id）
    另：会把 person->user 的映射保存到 interaction outputs 目录
    """
    logger.info("开始构建社交图（交互图 interaction graph）...")
    df = social_df.copy()

    # ========== 提取组合关系 ==========
    # 提取组合ID到成员person_id的映射
    group_mapping = defaultdict(set)
    for _, row in df.iterrows():
        group_id = str(row.get('user_id', ''))
        person_id = str(row.get('person_id', ''))
        if group_id and person_id and group_id != person_id:
            group_mapping[group_id].add(person_id)

    # 转换为列表格式
    group_mapping_serializable = {
        g: list(members) for g, members in group_mapping.items()
        if len(members) >= 2  # 只保存至少2个成员的组合
    }

    # 打印组合关系信息
    if group_mapping_serializable:
        logger.info(f"提取到 {len(group_mapping_serializable)} 个组合关系: {group_mapping_serializable}")

        # ========== 提取映射关系 ==========
        # 如果 social_df 中 user_id 实际是 short person codes（如 101,11），先尝试直接使用已有 user_id 字段
        # 但优先做 person_id->user_id 的一对一映射（如果提供了 stay_df）
    mapping = {}
    if infer_map and (stay_df is not None) and ("person_id" in df.columns):
        try:
            mapping = infer_person_to_user_mapping(df, stay_df)
            logger.info(f"infer mapping done, sample: { {k: v for k, v in list(mapping.items())[:10]} }")
        except Exception:
            logger.exception("infer_person_to_user_mapping 失败，继续使用原始 user_id")

    # 标准化：用 mapping 替换 person_id -> mapped_user；否则使用原 user_id
    # 结果列 'mapped_user' 为最终用于构图的 id（str）
    def _get_mapped_uid(row):
        pid = str(row.get("person_id", ""))
        uid = str(row.get("user_id", ""))
        if pid in mapping and mapping.get(pid) is not None:
            return str(mapping.get(pid))
        # 如果 user_id 看起来就是 long id（数字较大），优先用 user_id
        return uid

    df["mapped_user"] = df.apply(_get_mapped_uid, axis=1)

    # ========== 过滤掉组合ID，只保留真正的长用户ID ==========
    # 获取所有长用户ID（从mapping的values）
    long_user_ids = set([str(v) for v in mapping.values() if v is not None])

    # 过滤掉组合ID（如101, 11等），只保留长用户ID的记录
    # 注意：组合ID对应的mapped_user会是组合ID本身（如101），而不是长用户ID
    # 所以我们需要过滤掉那些mapped_user不在long_user_ids中的记录
    original_count = len(df)
    df = df[df["mapped_user"].isin(long_user_ids)].copy()
    logger.info(f"过滤组合ID后数据: {len(df)} 行 (原始: {original_count} 行)")

    # 如果没有数据，打印警告
    if len(df) == 0:
        logger.warning("过滤后无数据！检查mapping是否正确")
        # 退回使用原始数据，但标记为组合ID
        df = social_df.copy()
        df["mapped_user"] = df.apply(_get_mapped_uid, axis=1)


    # 计算 pairwise interactions
    pair_counts = Counter()
    df["date"] = pd.to_datetime(df["start_time"], errors="coerce").dt.date
    loc_entropy = _compute_location_entropy(df)
    for (poi, date), group in df.groupby(["poi", "date"]):
        rows = group.sort_values("start_time").to_dict("records")
        n = len(rows)
        for i in range(n):
            ui = str(rows[i]["mapped_user"])
            si = rows[i].get("start_time"); ei = rows[i].get("end_time")
            di = float(rows[i].get("dura", 0.0) or 0.0)
            for j in range(i+1, n):
                uj = str(rows[j]["mapped_user"])
                sj = rows[j].get("start_time"); ej = rows[j].get("end_time")
                dj = float(rows[j].get("dura", 0.0) or 0.0)
                if ui == uj:
                    continue
                try:
                    start_max = max(si, sj)
                    end_min = min(ei, ej)
                    overlap = (end_min - start_max).total_seconds() if (pd.notna(start_max) and pd.notna(end_min)) else 0.0
                except Exception:
                    overlap = 0.0
                score = 0.0
                if overlap > 0:
                    base = overlap / (max(di, dj, 1.0) + 1e-9)
                    time_bonus = math.log1p(min(di, dj))
                    score = float(1.0 * base + 0.5 * time_bonus + 0.2)
                else:
                    gap = None
                    try:
                        if ei is not pd.NaT and sj is not pd.NaT:
                            gap = (sj - ei).total_seconds()
                        elif ej is not pd.NaT and si is not pd.NaT:
                            gap = (si - ej).total_seconds()
                    except Exception:
                        gap = None
                    if gap is not None and abs(gap) <= 3600:
                        score = 0.05
                loc_h = float(loc_entropy.get(poi, 0.0))
                score = score * math.exp(-loc_h)
                if score > 0:
                    pair_counts[(ui, uj)] += score
                    pair_counts[(uj, ui)] += score

    # 构建 graph（nodes 为 mapped users）
    users = sorted(list(df["mapped_user"].astype(str).unique()))
    G = nx.Graph()
    entropy_dict = compute_user_entropy(df)
    for u in users:
        G.add_node(u, entropy=float(entropy_dict.get(str(u), 0.0)))

    # 邻居映射并保留 top_k
    neigh = {u: {} for u in users}
    for (u, v), w in pair_counts.items():
        if u in neigh:
            neigh[u][v] = neigh[u].get(v, 0.0) + float(w)

    for u in users:
        items = sorted(neigh.get(u, {}).items(), key=lambda x: -x[1])[:top_k]
        for v, w in items:
            if not G.has_node(v):
                G.add_node(v, entropy=float(entropy_dict.get(str(v), 0.0)))
            if G.has_edge(u, v):
                G[u][v]["weight"] = G[u][v].get("weight", 0.0) + float(w)
            else:
                G.add_edge(u, v, weight=float(w))

    logger.info(f"社交图构建完成：{G.number_of_nodes()} 节点，{G.number_of_edges()} 边")

    # 保存 mapping json（供外部检查和后续使用）
    try:
        if output_dir:
            # 使用传入的输出目录
            out_dir = output_dir
        else:
            # 默认使用当前时间戳目录
            out_dir = os.path.join("outputs", datetime.now().strftime("%Y%m%d_%H-%M-%S"), "social_analysis")

        os.makedirs(out_dir, exist_ok=True)
        mapping_out = os.path.join(out_dir, "person_to_user_map.json")

        # ========== 修改：保存包含组合关系的完整映射 ==========
        # 创建完整的映射数据结构
        full_mapping_data = {
            # 1. 原始映射：person_id -> long_user_id
            "person_to_long_id": mapping,

            # 2. 组合关系：group_id -> [person_id1, person_id2, ...]
            "group_mapping": group_mapping_serializable,

            # 3. 元数据
            "metadata": {
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "num_persons": len(mapping),
                "num_groups": len(group_mapping_serializable)
            }
        }

        with open(mapping_out, "w", encoding="utf-8") as f:
            json.dump(full_mapping_data, f, ensure_ascii=False, indent=2)
        logger.info(f"完整的person->user映射已保存：{mapping_out}")
        logger.info(f"  包含 {len(mapping)} 个人员映射")
        logger.info(f"  包含 {len(group_mapping_serializable)} 个组合关系")
        # ========== 结束修改 ==========

    except Exception:
        # 不致命
        logger.exception("保存映射文件失败")

    return G

# ========== 导出 + 可视化 ==========

def export_graph_files(G, out_prefix):
    files = []
    os.makedirs(out_prefix, exist_ok=True)
    graphml = os.path.join(out_prefix, "interaction_graph.graphml")
    gexf = os.path.join(out_prefix, "interaction_graph.gexf")
    nodes_csv = os.path.join(out_prefix, "interaction_graph_nodes.csv")
    edges_csv = os.path.join(out_prefix, "interaction_graph_edges.csv")
    pkl = os.path.join(out_prefix, "interaction_graph.pkl")

    try:
        nx.write_graphml(G, graphml)
        files.append(graphml)
    except Exception:
        logger.exception("写 graphml 失败")

    try:
        nx.write_gexf(G, gexf)
        files.append(gexf)
    except Exception:
        logger.exception("写 gexf 失败")

    try:
        with open(pkl, "wb") as f:
            pickle.dump(G, f)
        files.append(pkl)
    except Exception:
        logger.exception("写 pkl 失败")

    try:
        nodes = []
        for n, d in G.nodes(data=True):
            row = {"node": n}
            row.update({k: v for k, v in d.items()})
            nodes.append(row)
        pd.DataFrame(nodes).to_csv(nodes_csv, index=False, encoding='utf-8-sig')
        files.append(nodes_csv)
    except Exception:
        logger.exception("写 nodes csv 失败")

    try:
        edges = []
        for u, v, d in G.edges(data=True):
            row = {"u": u, "v": v}
            row.update({k: v for k, v in d.items()})
            edges.append(row)
        pd.DataFrame(edges).to_csv(edges_csv, index=False, encoding='utf-8-sig')
        files.append(edges_csv)
    except Exception:
        logger.exception("写 edges csv 失败")

    logger.info(f"interaction export 完成，文件: {files}")
    return files

def save_graph_png(G, out_path, title="Interaction Graph", node_size=300, figsize=(10, 8), seed=42):
    try:
        plt.figure(figsize=figsize)
        pos = nx.spring_layout(G, seed=seed)
        plt.axis("off")
        ent = [G.nodes[n].get("entropy", 0.0) for n in G.nodes()]
        if len(ent) > 0:
            ent_arr = np.array(ent, dtype=float)
            if ent_arr.max() - ent_arr.min() > 1e-9:
                ent_norm = (ent_arr - ent_arr.min()) / (ent_arr.max() - ent_arr.min() + 1e-12)
            else:
                ent_norm = np.zeros_like(ent_arr)
            sizes = (0.6 + ent_norm) * node_size * 2.0
        else:
            sizes = node_size

        weights = [G[u][v].get("weight", 1.0) for u, v in G.edges()]
        if len(weights) > 0:
            w_arr = np.array(weights, dtype=float)
            w_norm = (w_arr / (w_arr.max() + 1e-12)) * 3.0 + 0.5
        else:
            w_norm = 0.5

        nx.draw_networkx_nodes(G, pos, node_size=sizes)
        nx.draw_networkx_edges(G, pos, width=w_norm, alpha=0.8)
        nx.draw_networkx_labels(G, pos, font_size=9)
        plt.title(title)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()
        logger.info(f"保存交互社交图 PNG: {out_path}")
        return out_path
    except Exception:
        logger.exception("保存 interaction PNG 失败")
        return None


def save_interaction_graph(G, out_dir):
    """
    保存交互图到指定目录
    """
    try:
        os.makedirs(out_dir, exist_ok=True)

        # 保存主图文件
        files = export_graph_files(G, out_dir)

        # 创建可视化子目录
        viz_dir = os.path.join(out_dir, "viz")
        os.makedirs(viz_dir, exist_ok=True)

        # 保存PNG图像
        png_path = os.path.join(viz_dir, "interaction_graph.png")
        save_graph_png(G, png_path, title="Interaction Graph")

        # 可选：在viz目录中也保存一份图文件
        try:
            export_graph_files(G, viz_dir)
        except Exception:
            pass

        logger.info(f"交互图已保存到目录: {out_dir}")
        logger.info(f"主文件: {os.path.join(out_dir, 'interaction_graph.graphml')}")
        logger.info(f"主文件: {os.path.join(out_dir, 'interaction_graph.pkl')}")
        logger.info(f"可视化: {png_path}")

        return files
    except Exception:
        logger.exception("保存 interaction graph 失败")
        return []
