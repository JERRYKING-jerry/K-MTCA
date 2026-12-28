# model/poi_gcn.py
"""
POI GCN embedding builder（保留之前实现，新增稳健 POI 解析）
"""
import os, math, json
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
import torch, torch.nn as nn, torch.optim as optim
import csv

# haversine (meters)
def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    phi1 = math.radians(lat1); phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1); dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*(math.sin(dlambda/2.0)**2)
    return 2 * R * math.asin(math.sqrt(a))

# GCN layers (unchanged)
class SimpleGCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=bias)
    def forward(self, A_hat, X):
        return self.linear(A_hat.matmul(X))

class TwoLayerGCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.g1 = SimpleGCNLayer(in_dim, hidden_dim)
        self.act = nn.ReLU()
        self.g2 = SimpleGCNLayer(hidden_dim, out_dim)
    def forward(self, A_hat, X):
        h = self.g1(A_hat, X)
        h = self.act(h)
        h = self.g2(A_hat, h)
        return h

# -------------- 稳健 POI 读取辅助函数 --------------
def detect_delimiter_by_sniffer(path, sample_bytes=4096):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        sample = f.read(sample_bytes)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=[',','\t',';','|'])
        return dialect.delimiter
    except Exception:
        # fallback
        return ','

def read_poi_robust(filepath: str) -> pd.DataFrame:
    """
    读取 POI 文件（兼容有 header/无 header、逗号/制表符等）
    最终返回 DataFrame, 列名确保有 ['poi_id','lat','lon']（若无则尝试推断）
    """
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

    # 若没识别到 lat/lon，尝试用前两个 numeric 列并通过值域判断（lat in [-90,90]）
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

    # ensure poi_id exists
    if 'poi_id' not in df.columns:
        df = df.reset_index().rename(columns={'index':'poi_id'})
    df['poi_id'] = df['poi_id'].astype(str)

    # coerce numeric
    if 'lat' in df.columns:
        df['lat'] = pd.to_numeric(df['lat'], errors='coerce')
    else:
        df['lat'] = np.nan
    if 'lon' in df.columns:
        df['lon'] = pd.to_numeric(df['lon'], errors='coerce')
    else:
        df['lon'] = np.nan

    # 如果读入后 lat 的均值异常（>90）且 lon 在 [-90,90]，可能 lat/lon 顺序被反置 —— 交换
    try:
        if not df['lat'].isna().all() and df['lat'].mean() > 90 and (not df['lon'].isna().all()) and (-90 < df['lon'].mean() < 90):
            tmp = df['lat'].copy()
            df['lat'] = df['lon']
            df['lon'] = tmp
    except Exception:
        pass

    return df.reset_index(drop=True)

# -------------- GCN 构造（保持原逻辑） --------------
def _build_adj_spatial(poi_df, k=4, category_boost=1.5):
    coords = poi_df[['lat','lon']].values.astype(float)
    if len(coords) == 0:
        return np.zeros((0,0))
    from sklearn.neighbors import NearestNeighbors
    nbr = NearestNeighbors(n_neighbors=min(k+1, len(coords)), algorithm='auto').fit(coords)
    distances, indices = nbr.kneighbors(coords)
    N = len(coords); A = np.zeros((N,N), dtype=float)
    for i in range(N):
        for j_idx in range(1, indices.shape[1]):
            j = indices[i, j_idx]
            d_m = haversine_m(coords[i,0], coords[i,1], coords[j,0], coords[j,1])
            w = 1.0 / (1.0 + d_m)
            try:
                if str(poi_df.iloc[i].get('category','')).strip() != "" and str(poi_df.iloc[i].get('category')) == str(poi_df.iloc[j].get('category')):
                    w *= category_boost
            except Exception:
                pass
            A[i,j] = w; A[j,i] = w
    return A

def _normalize_adj(A: np.ndarray) -> np.ndarray:
    if A.size == 0:
        return A
    A2 = A.copy()
    N = A2.shape[0]
    A2 = A2 + np.eye(N, dtype=float)
    deg = A2.sum(axis=1)
    deg_sqrt_inv = np.diag(1.0 / np.sqrt(np.where(deg==0, 1.0, deg)))
    A_hat = deg_sqrt_inv.dot(A2).dot(deg_sqrt_inv)
    return A_hat

def build_poi_gcn_embeddings(poi_path: str = "data/POI_data.txt",
                             k: int = 3,
                             category_boost: float = 1.5,
                             hidden_dim: int = 64,
                             out_dim: int = 16,
                             epochs: int = 300,
                             lr: float = 1e-2,
                             pca_dim: int = None,
                             device: str = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    poi_df = read_poi_robust(poi_path)
    if poi_df is None or poi_df.empty:
        return pd.DataFrame(), {}
    # normalize columns
    poi_df = poi_df.reset_index(drop=True)
    A = _build_adj_spatial(poi_df, k=k, category_boost=category_boost)
    if A.size == 0:
        # fallback: random embeddings
        poi_df['emb_vec'] = [np.zeros(out_dim).tolist() for _ in range(len(poi_df))]
        poi_vectors = {str(poi_df.at[i,'poi_id']): np.array(poi_df.at[i,'emb_vec'], dtype=float) for i in range(len(poi_df))}
        return poi_df, poi_vectors

    A_hat = _normalize_adj(A)
    coords = poi_df[['lat','lon']].values.astype(float)
    coords_mean = coords.mean(axis=0); coords_std = coords.std(axis=0); coords_std[coords_std==0]=1.0
    coords_norm = (coords - coords_mean) / coords_std

    cats = poi_df.get('category', pd.Series(['']*len(poi_df))).astype(str).fillna('').values
    unique_cats = sorted(list(set(cats)))
    cat_idx = {c:i for i,c in enumerate(unique_cats)}
    cat_onehot = np.zeros((len(cats), max(1,len(unique_cats))), dtype=float)
    for i,c in enumerate(cats):
        if c in cat_idx:
            cat_onehot[i, cat_idx[c]] = 1.0

    X_init = np.hstack([coords_norm, cat_onehot])
    X_init = np.nan_to_num(X_init, nan=0.0)

    A_hat_t = torch.from_numpy(A_hat).float().to(device)
    X_t = torch.from_numpy(X_init).float().to(device)

    n_nodes, in_dim = X_init.shape

    model = TwoLayerGCN(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    target = A_hat_t.matmul(X_t).detach()

    model.train()
    for ep in range(epochs):
        opt.zero_grad()
        out = model(A_hat_t, X_t)
        smooth = A_hat_t.matmul(out)
        loss = loss_fn(smooth, out)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        emb = model(A_hat_t, X_t).cpu().numpy()

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms==0] = 1.0
    emb_normed = emb / norms

    if pca_dim is None:
        pca_dim = out_dim
    if pca_dim < emb_normed.shape[1]:
        pca = PCA(n_components=pca_dim)
        emb_reduced = pca.fit_transform(emb_normed)
        emb_reduced = emb_reduced / np.linalg.norm(emb_reduced, axis=1, keepdims=True)
        emb_final = np.nan_to_num(emb_reduced)
    else:
        emb_final = emb_normed

    poi_df['emb_vec'] = [emb_final[i].astype(float).tolist() for i in range(emb_final.shape[0])]
    poi_vectors = {str(poi_df.at[i,'poi_id']): np.array(poi_df.at[i,'emb_vec'], dtype=float) for i in range(len(poi_df))}

    return poi_df, poi_vectors


def process_poi_embeddings(poi_path, poi_cache, outputs_ts_dir, logger):
    """处理POI embedding生成与加载"""
    poi_df = pd.DataFrame()
    poi_vectors = {}
    A_hat = None

    try:
        analysis_dir = os.path.join(outputs_ts_dir, "social_analysis")
        os.makedirs(analysis_dir, exist_ok=True)

        # 稳健读取 POI
        try:
            poi_df = read_poi_robust(poi_path)
            logger.info(f"POI 读取完成，POI 行数: {len(poi_df)}")
        except Exception:
            logger.exception("稳健读取 POI 失败，poi_df 置为空")
            poi_df = pd.DataFrame()

        # 如果存在缓存文件则优先读取 emb cache
        if os.path.exists(poi_cache) and os.path.getsize(poi_cache) > 0:
            poi_cache_df = pd.read_csv(poi_cache, encoding='utf-8-sig')
            if 'emb_json' in poi_cache_df.columns:
                poi_cache_df['emb_vec'] = poi_cache_df['emb_json'].apply(
                    lambda s: json.loads(s) if pd.notna(s) else None)
                poi_vectors = {str(r['poi_id']): np.array(r['emb_vec'], dtype=float) for _, r in poi_cache_df.iterrows()
                               if r.get('emb_vec') is not None}
                poi_df = poi_cache_df
                logger.info("加载 poi_embeddings 缓存成功")
        else:
            # 若 poi_df 可用且你希望生成 embedding，可调用 build_poi_gcn_embeddings
            if (poi_df is not None) and (not poi_df.empty):
                try:
                    res = build_poi_gcn_embeddings(poi_path, k=3, out_dim=32, pca_dim=16, epochs=200)
                    # 兼容返回 (poi_df, poi_vectors) 或 (poi_df, poi_vectors, A_hat)
                    if isinstance(res, tuple):
                        if len(res) == 3:
                            poi_df, poi_vectors, A_hat = res
                        elif len(res) == 2:
                            poi_df, poi_vectors = res
                        else:
                            poi_df, poi_vectors = res[0], res[1]
                    else:
                        poi_df, poi_vectors = res
                    # 写缓存
                    try:
                        df_save = poi_df.copy()
                        if 'emb_vec' in df_save.columns:
                            df_save['emb_json'] = df_save['emb_vec'].apply(lambda v: json.dumps([float(x) for x in v],
                                                                                                ensure_ascii=False) if v is not None else "[]")
                        df_save.to_csv(poi_cache, index=False, encoding='utf-8-sig')
                        logger.info("已生成并缓存 POI embedding")
                    except Exception:
                        logger.exception("生成 poi_embeddings 缓存失败（继续）")
                except Exception:
                    logger.exception("生成 POI embedding 失败（继续，不阻断）")

        # 保存 poi_embeddings 到 analysis_dir
        try:
            if (poi_df is not None) and (not poi_df.empty):
                poi_save = poi_df.copy()
                if 'emb_vec' in poi_save.columns:
                    poi_save['emb_json'] = poi_save['emb_vec'].apply(
                        lambda v: json.dumps([float(x) for x in v], ensure_ascii=False) if v is not None else "[]")
                poi_save.to_csv(os.path.join(analysis_dir, "poi_embeddings.csv"), index=False, encoding='utf-8-sig')
        except Exception:
            logger.exception("保存 poi_embeddings 到 analysis_dir 失败")

        logger.info(f"POI embedding 完成，POI 数量: {len(poi_df)}")
    except Exception as e:
        logger.exception(f"POI embedding 失败: {e}")
        poi_df = pd.DataFrame()
        poi_vectors = {}

    return poi_df, poi_vectors, A_hat

if __name__ == "__main__":
    poi_df, poi_vectors = build_poi_gcn_embeddings("data/POI_data.txt", out_dim=16, pca_dim=16, epochs=100)
    out_csv = "data/poi_embeddings.csv"
    if not poi_df.empty:
        df_save = poi_df.copy()
        df_save['emb_json'] = df_save['emb_vec'].apply(lambda v: json.dumps([float(x) for x in v], ensure_ascii=False))
        df_save.to_csv(out_csv, index=False, encoding='utf-8-sig')
        print(f"Saved POI embeddings to {out_csv}")
    else:
        print("POI empty, skipped saving embeddings.")
