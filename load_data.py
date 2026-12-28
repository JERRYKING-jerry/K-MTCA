import os
import logging
from datetime import datetime
import pandas as pd
import numpy as np

# optional dependency for encoding detection; if not present we fallback gracefully
try:
    import chardet
except Exception:
    chardet = None

# logger - 只获取logger，不配置handler（由main.py统一配置）
logger = logging.getLogger("EmotionDetect.load_data")

# -------------------------
# 小工具：尝试多编码读取（返回 DataFrame 或 None）
# -------------------------
def _try_read_with_encodings(path, seps=["\t", ",", r"\s+"], encodings=None, nrows=None, header=None):
    """
    尝试使用若干编码与分隔符读取文件，返回第一个成功的 DataFrame 或 None。
    使用 pandas.read_csv 的 on_bad_lines='skip' 来替代过时的 error_bad_lines。
    """
    if encodings is None:
        encodings = ['utf-8', 'gbk', 'latin-1']
    # try provided encodings first
    for enc in encodings:
        for sep in seps:
            try:
                df = pd.read_csv(path, sep=sep, engine='python', header=header, encoding=enc,
                                 nrows=nrows, on_bad_lines='skip')
                return df
            except Exception:
                continue
    # fallback: chardet detect
    if chardet is not None:
        try:
            with open(path, 'rb') as f:
                raw = f.read(4096)
            det = chardet.detect(raw)
            enc = det.get("encoding", "utf-8")
            for sep in seps:
                try:
                    df = pd.read_csv(path, sep=sep, engine='python', header=header, encoding=enc,
                                     nrows=nrows, on_bad_lines='skip')
                    return df
                except Exception:
                    continue
        except Exception:
            pass
    # last resort: read as latin-1 whole file and split lines by \t
    try:
        with open(path, 'rb') as f:
            txt = f.read().decode('latin-1', errors='replace')
        rows = [line.split('\t') for line in txt.splitlines() if line.strip() != ""]
        if len(rows) == 0:
            return None
        # pad to equal length
        maxc = max(len(r) for r in rows)
        rows2 = [r + [""]*(maxc-len(r)) for r in rows]
        df = pd.DataFrame(rows2)
        return df
    except Exception:
        return None


# -------------------------
# 判定是否为 POI 文件（按文件名或样例列与经纬范围）
# -------------------------
def _looks_like_poi_by_sample(df_sample):
    """
    如果样本列数较少（<=5）且第二列、第三列数值落在 lon/lat 的合理范围，
    则很可能是 POI（id lon lat name ...）
    """
    if df_sample is None or df_sample.shape[1] < 3:
        return False
    try:
        # take first row non-null numeric candidates
        s1 = df_sample.iloc[0, 1]
        s2 = df_sample.iloc[0, 2]
        # try float
        lon = float(s1)
        lat = float(s2)
        if 100.0 <= lon <= 130.0 and 0.0 <= lat <= 60.0 and df_sample.shape[1] <= 6:
            return True
    except Exception:
        return False
    return False


# -------------------------
# 读取单个轨迹文件（稳健）
# -------------------------
def load_single_traj_file(path):
    """
    尝试读取单个 txt 文件为轨迹 DataFrame。
    如果文件显著像 POI（按文件名或样例判断），返回 None（caller 会跳过）。
    返回的 DataFrame 尽量包含列: lat, lon, time, user_id, poi, epoch, emo （缺的列会补 NA）
    """
    basename = os.path.basename(path)
    lname = basename.lower()
    # quick filename heuristic
    if 'poi' in lname:
        logger.info(f"跳过 POI 文件（按文件名检测）: {path}")
        return None

    # read small sample to guess structure
    sample = _try_read_with_encodings(path, nrows=5, header=None)
    if sample is None:
        logger.warning(f"无法读取样本行: {path}，跳过该文件")
        return None

    # if sample suggests POI, skip
    if _looks_like_poi_by_sample(sample):
        logger.info(f"检测到疑似 POI 文件（按样例判断），跳过作为轨迹: {path}")
        return None

    # now try to read full file, prefer header=None (no header)
    df = _try_read_with_encodings(path, header=None)
    if df is None:
        logger.warning(f"无法读取文件为表格: {path}，跳过")
        return None

    # At this point df is read; try to identify lat/lon columns by numeric ranges
    coln = df.shape[1]
    # If already 7 columns, assume layout possibly correct; map to expected names if needed
    if coln == 7:
        # if any column names are not strings (header=None) we just assign
        df.columns = ['lat','lon','time','user_id','poi','epoch','emo']
        return df

    # attempt to find lat/lon indices by checking numeric ranges
    lat_idx = lon_idx = None
    for i in range(df.shape[1]):
        col = df.iloc[:, i]
        # try parse numeric
        try:
            col_num = pd.to_numeric(col, errors='coerce').dropna()
            if col_num.empty:
                continue
            v = float(col_num.iloc[0])
            if -90.0 <= v <= 90.0:
                # candidate for lat
                if lat_idx is None:
                    lat_idx = i
                elif lon_idx is None and i != lat_idx:
                    lon_idx = i
            elif -180.0 <= v <= 180.0:
                # likely lon
                if lon_idx is None:
                    lon_idx = i
        except Exception:
            continue

    # if we found lat and lon and they are different, reconstruct reasonable DF
    if lat_idx is not None and lon_idx is not None and lat_idx != lon_idx:
        try:
            newdf = pd.DataFrame()
            newdf['lat'] = pd.to_numeric(df.iloc[:, lat_idx], errors='coerce')
            newdf['lon'] = pd.to_numeric(df.iloc[:, lon_idx], errors='coerce')

            # try to find epoch-like column (big numbers)
            epoch_idx = None
            for i in range(df.shape[1]):
                if i in (lat_idx, lon_idx):
                    continue
                col = pd.to_numeric(df.iloc[:, i], errors='coerce')
                if col.notna().any():
                    med = col.dropna().median()
                    if pd.notna(med) and (med > 1e9 or med > 1e5):
                        epoch_idx = i
                        break
            if epoch_idx is not None:
                newdf['epoch'] = pd.to_numeric(df.iloc[:, epoch_idx], errors='coerce')
            else:
                # try time-like column (strings containing ':')
                time_idx = None
                for i in range(df.shape[1]):
                    if i in (lat_idx, lon_idx):
                        continue
                    try:
                        cnt = df.iloc[:, i].astype(str).head(20).str.contains(':').sum()
                        if cnt > 0:
                            time_idx = i
                            break
                    except Exception:
                        continue
                if time_idx is not None:
                    newdf['time'] = df.iloc[:, time_idx].astype(str)

            # user_id fallback: filename (without ext)
            newdf['user_id'] = os.path.splitext(basename)[0]
            newdf['poi'] = pd.NA
            newdf['emo'] = pd.NA
            return newdf
        except Exception:
            logger.warning(f"按 lat/lon 识别并重构失败: {path}")

    # If we can't reconstruct, skip file (avoid throwing)
    logger.warning(f"文件 {path} 列数 ({coln}) 与轨迹格式不匹配，已跳过（若这是 POI，请确保文件名包含 'poi'）")
    return None


# -------------------------
# 读取 POI（专用函数），供 poi_gcn 使用
# -------------------------
def load_poi_data(poi_path: str = "./data/POI_data.txt") -> pd.DataFrame:
    """
    专门读取 POI 文件，返回 DataFrame（尽量解析列：id, lon, lat, name, tag）
    支持不同列数（若 header 存在则保留 header）
    """
    if not os.path.exists(poi_path):
        logger.warning(f"POI 文件不存在: {poi_path}")
        return pd.DataFrame()

    # try read with header first
    df = _try_read_with_encodings(poi_path, header=0)
    if df is None:
        df = _try_read_with_encodings(poi_path, header=None)
    if df is None:
        logger.warning(f"无法读取 POI 文件: {poi_path}")
        return pd.DataFrame()

    # normalize common patterns if header was absent
    if df.shape[1] >= 5:
        # keep first 5 columns as ['poi_id','lon','lat','name','tag']
        df = df.iloc[:, :5]
        df.columns = ['poi_id', 'lon', 'lat', 'name', 'tag']
    elif df.shape[1] == 4:
        df.columns = ['poi_id', 'lon', 'lat', 'name']
        df['tag'] = ''
    else:
        # leave as-is, but try to coerce numeric lat/lon if present
        cols = list(df.columns)
        if df.shape[1] >= 3:
            try:
                df.iloc[:, 1] = pd.to_numeric(df.iloc[:, 1], errors='coerce')
                df.iloc[:, 2] = pd.to_numeric(df.iloc[:, 2], errors='coerce')
            except Exception:
                pass
    # coerce lat/lon numeric
    if 'lat' in df.columns:
        df['lat'] = pd.to_numeric(df['lat'], errors='coerce')
    if 'lon' in df.columns:
        df['lon'] = pd.to_numeric(df['lon'], errors='coerce')

    logger.info(f"POI 读取完成: {poi_path}, 行数={len(df)}, 列数={df.shape[1]}")
    return df


# -------------------------
# 主加载函数：返回 (traj_df, social_df)
# -------------------------
def load_data(data_folder: str = "./data"):
    """
    Scan data_folder, read .txt as trajectory files (skipping POI-like files),
    read social.xlsx if exists.
    Returns: traj_df (concatenated) and social_df.
    """
    if not os.path.exists(data_folder):
        logger.error(f"data folder not found: {data_folder}")
        return pd.DataFrame(), pd.DataFrame()

    txt_files = sorted([f for f in os.listdir(data_folder) if f.lower().endswith('.txt')])
    if not txt_files:
        logger.info("[WARN] data/ 下没有 txt 文件")
    else:
        logger.info(f"[INFO] 共检测到 {len(txt_files)} 个 txt 文件，开始读取 ...")

    traj_dfs = []
    for fn in txt_files:
        path = os.path.join(data_folder, fn)
        logger.info(f"[INFO] >>> 读取轨迹文件: {path}")
        df = load_single_traj_file(path)
        if df is None:
            continue
        # 标记来源文件
        df['source_file'] = fn
        # ensure essential columns exist
        for c in ['lat','lon','time','user_id','poi','epoch','emo']:
            if c not in df.columns:
                df[c] = pd.NA
        traj_dfs.append(df[['lat','lon','time','user_id','poi','epoch','emo','source_file']])

    if traj_dfs:
        traj_df = pd.concat(traj_dfs, ignore_index=True)
    else:
        traj_df = pd.DataFrame(columns=['lat','lon','time','user_id','poi','epoch','emo','source_file'])

    # try parse times
    if 'time' in traj_df.columns:
        try:
            traj_df['time_parsed'] = pd.to_datetime(traj_df['time'], errors='coerce')
        except Exception:
            traj_df['time_parsed'] = pd.to_datetime(traj_df['time'].astype(str), errors='coerce')
    else:
        traj_df['time_parsed'] = pd.NaT

    traj_df['epoch_num'] = pd.to_numeric(traj_df['epoch'], errors='coerce')

    # load social.xlsx if exists
    social_path_xlsx = os.path.join(data_folder, "social.xlsx")
    social_df = pd.DataFrame()
    if os.path.exists(social_path_xlsx):
        try:
            social_df = pd.read_excel(social_path_xlsx, engine='openpyxl')
            logger.info(f"读取 social.xlsx: rows={len(social_df)}")
        except Exception:
            try:
                social_df = pd.read_excel(social_path_xlsx)
                logger.info(f"读取 social.xlsx (fallback): rows={len(social_df)}")
            except Exception:
                logger.exception("读取 social.xlsx 失败，返回空 social_df")
                social_df = pd.DataFrame()
    else:
        logger.info("social.xlsx 不存在，忽略 social 数据")

    logger.info(f"加载完成：轨迹 {len(traj_df)} 行，social {len(social_df)} 行")
    return traj_df, social_df


# quick checks (same interface as before)
def quick_data_checks(df):
    print("\n=== quick_data_checks ===")
    print("rows:", len(df))
    print("columns:", list(df.columns))
    if 'lat' in df.columns and 'lon' in df.columns:
        try:
            print("lat range:", df['lat'].min(), df['lat'].max())
            print("lon range:", df['lon'].min(), df['lon'].max())
        except Exception:
            pass
    if 'user_id' in df.columns:
        try:
            print("unique users:", df['user_id'].nunique())
            print("top users:\n", df['user_id'].value_counts().head(5))
        except Exception:
            pass


# if run directly
if __name__ == "__main__":
    # 直接运行时配置基本日志
    import sys
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        stream=sys.stdout
    )
    td, sd = load_data("./data")
    quick_data_checks(td)