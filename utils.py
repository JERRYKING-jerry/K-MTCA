import json
import logging
import math
import os
import pickle
import glob

import networkx as nx
import numpy as np
import pandas as pd


def haversine(lat1, lon1, lat2, lon2):
    R = 6371e3
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


def find_latest_outputs_dir(outputs_base="outputs"):
    """
    返回 outputs 下最新修改的子目录（如果存在），否则返回 None。
    优先返回含 social_analysis 子目录的目录；否则返回最近修改的子目录。
    """
    try:
        if not os.path.exists(outputs_base):
            return None
        subdirs = [d for d in glob.glob(os.path.join(outputs_base, "*")) if os.path.isdir(d)]
        if not subdirs:
            return None
        cand = []
        for d in subdirs:
            if os.path.exists(os.path.join(d, "social_analysis")):
                cand.append(d)
        if cand:
            cand.sort(key=lambda x: os.path.getmtime(x), reverse=True)
            return cand[0]
        subdirs.sort(key=lambda x: os.path.getmtime(x), reverse=True)
        return subdirs[0]
    except Exception:
        return None

# ----------------- social_graph 保存/可视化工具 -----------------
def save_and_visualize_social_graph(A_hat_local: np.ndarray,
                                    poi_df_local: pd.DataFrame,
                                    analysis_dir_local: str,
                                    weight_threshold: float = 1e-4,
                                    top_k_per_node: int = None,
                                    logger: logging.Logger = None):
    """
    将 A_hat 保存为 npy；将稀疏化 graph 保存为 pickle/graphml/edges.csv/nodes.csv；
    另外生成 A_hat 热力图和 network 可视化（当节点数较小时）。
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    os.makedirs(analysis_dir_local, exist_ok=True)
    # 保存矩阵
    try:
        npy_path = os.path.join(analysis_dir_local, "social_graph_adj.npy")
        np.save(npy_path, A_hat_local)
        logger.info(f"保存 A_hat 到 {npy_path}")
    except Exception:
        logger.exception("保存 A_hat.npy 失败")

    # 构建 poi_order（保持与 A_hat 行列一致）
    try:
        poi_order = list(poi_df_local.reset_index(drop=True)['poi_id'].astype(str).values)
        idx_map = {i: str(poi_order[i]) for i in range(len(poi_order))}
    except Exception:
        N = A_hat_local.shape[0]
        idx_map = {i: str(i) for i in range(N)}
        poi_order = [idx_map[i] for i in range(N)]

    G_sim = nx.Graph()
    # 添加节点属性
    for i, pid in idx_map.items():
        attrs = {'poi_id': str(pid)}
        if i < len(poi_df_local):
            try:
                row = poi_df_local.iloc[i]
                attrs['lat'] = float(row.get('lat', np.nan)) if pd.notna(row.get('lat', np.nan)) else np.nan
                attrs['lon'] = float(row.get('lon', np.nan)) if pd.notna(row.get('lon', np.nan)) else np.nan
                attrs['category'] = str(row.get('category', '')) if 'category' in row.index else ''
                if 'emb_vec' in row.index and pd.notna(row.get('emb_vec')):
                    emb = row['emb_vec']
                    try:
                        if isinstance(emb, str):
                            emb = json.loads(emb)
                        attrs['emb_dim'] = len(emb) if emb is not None else 0
                    except Exception:
                        attrs['emb_dim'] = 0
                else:
                    attrs['emb_dim'] = 0
            except Exception:
                attrs['lat'] = np.nan;
                attrs['lon'] = np.nan;
                attrs['category'] = '';
                attrs['emb_dim'] = 0
        else:
            attrs['lat'] = np.nan;
            attrs['lon'] = np.nan;
            attrs['category'] = '';
            attrs['emb_dim'] = 0
        G_sim.add_node(f"P_{attrs['poi_id']}", **attrs)

    N = A_hat_local.shape[0]
    # 稀疏化选择：top_k_per_node 或 全局 threshold
    if top_k_per_node is not None:
        for i in range(N):
            row = A_hat_local[i].copy()
            row[i] = 0.0
            top_idx = np.argsort(row)[::-1][:top_k_per_node]
            for j in top_idx:
                if j == i:
                    continue
                try:
                    w = float(row[j])
                except Exception:
                    continue
                if w <= 0.0:
                    continue
                # 保证边只添加一次（无向）
                if i < j:
                    if w >= weight_threshold:
                        G_sim.add_edge(f"P_{idx_map[i]}", f"P_{idx_map[j]}", weight=w)
                else:
                    if w >= weight_threshold:
                        G_sim.add_edge(f"P_{idx_map[j]}", f"P_{idx_map[i]}", weight=w)
    else:
        for i in range(N):
            for j in range(i + 1, N):
                try:
                    w = float(A_hat_local[i, j])
                except Exception:
                    continue
                if np.isfinite(w) and w >= weight_threshold:
                    G_sim.add_edge(f"P_{idx_map[i]}", f"P_{idx_map[j]}", weight=w)

    if G_sim.number_of_nodes() == 0 or G_sim.number_of_edges() == 0:
        logger.warning("生成的 social_graph 为空或无边（可能 threshold 太高 / A_hat 为零矩阵）")

    # 保存 graph 文件
    try:
        # 保存为 pickle（使用 pickle.dump 替代 nx.write_gpickle）
        pickle_p = os.path.join(analysis_dir_local, "social_graph_poi_sim.pkl")
        with open(pickle_p, 'wb') as f:
            pickle.dump(G_sim, f, protocol=pickle.HIGHEST_PROTOCOL)

        # 保存为 graphml
        graphml_p = os.path.join(analysis_dir_local, "social_graph_poi_sim.graphml")
        nx.write_graphml(G_sim, graphml_p)

        # edge list csv
        edges_csv = os.path.join(analysis_dir_local, "social_graph_edges.csv")
        with open(edges_csv, "w", encoding='utf-8-sig', newline='') as ef:
            import csv as _csv
            w = _csv.writer(ef)
            w.writerow(["u", "v", "weight"])
            for u, v, d in G_sim.edges(data=True):
                w.writerow([u, v, d.get("weight", 0.0)])

        # node attrs csv
        nodes_csv = os.path.join(analysis_dir_local, "social_graph_nodes.csv")
        with open(nodes_csv, "w", encoding='utf-8-sig', newline='') as nf:
            import csv as _csv
            writer = _csv.DictWriter(nf, fieldnames=["node", "poi_id", "lat", "lon", "category", "emb_dim"])
            writer.writeheader()
            for n, d in G_sim.nodes(data=True):
                writer.writerow({
                    "node": n,
                    "poi_id": d.get("poi_id", ""),
                    "lat": d.get("lat", ""),
                    "lon": d.get("lon", ""),
                    "category": d.get("category", ""),
                    "emb_dim": d.get("emb_dim", 0)
                })

        logger.info(f"保存 social_graph 文件：{pickle_p}, {graphml_p}, {edges_csv}, {nodes_csv}")
    except Exception as e:
        logger.error(f"保存 social_graph 文件失败: {e}")
        logger.exception(e)

    # 绘制 A_hat 热力图（若维度太大则 downsample）
    try:
        import matplotlib.pyplot as plt
        fig_hm = plt.figure(figsize=(8, 8))
        ax = fig_hm.add_subplot(111)
        maxdim = 500
        if A_hat_local.shape[0] > maxdim:
            idxs = np.linspace(0, A_hat_local.shape[0] - 1, maxdim).astype(int)
            small = A_hat_local[np.ix_(idxs, idxs)]
            im = ax.imshow(small, aspect='auto')
            ax.set_title(f"A_hat heatmap (downsampled {maxdim}x{maxdim})")
        else:
            im = ax.imshow(A_hat_local, aspect='auto')
            ax.set_title("A_hat heatmap")
        fig_hm.colorbar(im, ax=ax)
        hm_path = os.path.join(analysis_dir_local, "social_graph_A_hat_heatmap.png")
        fig_hm.savefig(hm_path, dpi=200, bbox_inches='tight')
        plt.close(fig_hm)
        logger.info(f"保存 A_hat 热力图：{hm_path}")
    except Exception:
        logger.exception("绘制/保存 A_hat 热力图失败")

    # network 可视化（仅节点数较小时）
    try:
        import matplotlib.pyplot as plt
        n_nodes = G_sim.number_of_nodes()
        if 0 < n_nodes <= 500:
            fig = plt.figure(figsize=(10, 10))
            pos = nx.spring_layout(G_sim, k=0.5, iterations=500)
            # pos = nx.spring_layout(G_sim, k=0.3, seed=42)
            deg = dict(G_sim.degree(weight='weight'))
            node_sizes = [max(20, deg.get(n, 1) * 10) for n in G_sim.nodes()]
            nx.draw_networkx_nodes(G_sim, pos, node_size=node_sizes, node_color=list(deg.values()))
            nx.draw_networkx_edges(G_sim, pos, alpha=0.3)
            labels = {n: d.get('poi_id') for n, d in list(G_sim.nodes(data=True))[:50]}
            nx.draw_networkx_labels(G_sim, pos, labels, font_size=8)
            plt.title("social_graph (poi similarity) visualization")
            net_path = os.path.join(analysis_dir_local, "social_graph_network.png")
            fig.savefig(net_path, dpi=200, bbox_inches='tight')
            plt.close(fig)
            logger.info(f"保存 social_graph 网络图：{net_path}")
        else:
            logger.info("节点过多（>500）或无节点，跳过完整 network 可视化；建议用 Gephi 打开 graphml 或抽样可视化")
    except Exception:
        logger.exception("绘制/保存 network 可视化失败")

    return G_sim