# model/detect_stay_points.py
"""
改进版 Traj-DBSCAN 停留点检测（用户 -> 每日 双重循环）
输出规范（按用户/按总体）与可视化已按要求调整：
 - data/stay_points.csv                <- 总结果（覆盖，不带时间戳）
 - data/stay_points_<person>.csv       <- 每人停留点（覆盖）
 - outputs/<ts>/run.log                <- 本次运行日志（append）
 - outputs/<ts>/stay_points/           <- 本次运行停留点相关文件（csv + per-person/day plots + overview）
   - stay_points_<ts>.csv              <- 汇总（带时间戳，仅保存在 outputs 下）
   - per-person/day pngs               <- e.g. stay_points/<person>/<YYYY-MM-DD>.png
   - stay_points_overview.png
"""
import os
import sys
import logging
from datetime import datetime
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from tqdm import tqdm
import warnings
import matplotlib.pyplot as plt

from utils import haversine, find_latest_outputs_dir


# -------------------------
# 控制台 / 编码 兼容（尽力）
# -------------------------
def _setup_console_utf8():
    try:
        if sys.platform == "win32":
            import ctypes
            kernel32 = ctypes.windll.kernel32
            try:
                kernel32.SetConsoleOutputCP(65001)
                kernel32.SetConsoleCP(65001)
            except Exception:
                pass
            try:
                if hasattr(sys.stdout, "reconfigure"):
                    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
                if hasattr(sys.stderr, "reconfigure"):
                    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
            except Exception:
                pass
    except Exception:
        pass


_setup_console_utf8()


# -------------------------
# logger helper（写到 outputs/<ts>/run.log）
# -------------------------
def _make_local_logger(outputs_ts_dir: str, name: str = "detect_stay_points"):
    os.makedirs(outputs_ts_dir, exist_ok=True)
    logfile = os.path.join(outputs_ts_dir, "run.log")
    logger = logging.getLogger(f"{name}_local")
    logger.setLevel(logging.DEBUG)
    # 避免重复 handler
    if not logger.handlers:
        fh = logging.FileHandler(logfile, mode='a', encoding='utf-8')
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        logger.addHandler(fh)
        ch = logging.StreamHandler(sys.__stdout__)
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        logger.addHandler(ch)
    logger.logfile = logfile
    logger.outputs_dir = outputs_ts_dir
    return logger


# -------------------------
# 小工具
# -------------------------
def _ll_to_xy(latitudes, longitudes):
    lat = np.asarray(latitudes, dtype=float)
    lon = np.asarray(longitudes, dtype=float)
    if len(lat) == 0:
        return np.zeros((0, 2))
    mean_lat = np.nanmean(lat)
    kx = 111320.0 * np.cos(np.deg2rad(mean_lat))
    ky = 110574.0
    x = (lon - 0.0) * kx
    y = (lat - 0.0) * ky
    xy = np.vstack([x, y]).T
    return xy


def _majority_label(series):
    vals = [v for v in series.tolist() if (pd.notna(v) and str(v) != '')]
    if len(vals) == 0:
        return -1
    c = Counter(vals)
    return c.most_common(1)[0][0]


def _looks_like_time_only(s):
    try:
        if pd.isna(s):
            return False
        import re
        return bool(re.fullmatch(r'\d{1,2}:\d{2}(:\d{2})?', str(s).strip()))
    except Exception:
        return False


def _looks_like_date_only(s):
    try:
        if pd.isna(s):
            return False
        import re
        return bool(re.search(r'\d{4}[-/]\d{1,2}[-/]\d{1,2}', str(s)))
    except Exception:
        return False


# -------------------------
# 屏蔽 pandas 的 warn 参数弃用提示（上下文管理）
# -------------------------
import contextlib


@contextlib.contextmanager
def _suppress_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


# -------------------------
# 合并相近停留段（简单实现）
# -------------------------
def _merge_close_segments(segments, gap_thresh, spatial_eps_m):
    if not segments:
        return []
    segs = sorted(segments, key=lambda x: x['st'])
    merged = [segs[0].copy()]
    for s in segs[1:]:
        last = merged[-1]
        if s['st'] - last['en'] <= gap_thresh and haversine(last['lat'], last['lon'], s['lat'],
                                                            s['lon']) <= spatial_eps_m * 2.0:
            # merge
            last['en'] = max(last['en'], s['en'])
            last['en_date'] = s.get('en_date', last.get('en_date'))
            last['dura'] = last['en'] - last['st']
            last['n_points'] = last.get('n_points', 0) + s.get('n_points', 0)
            # 简单更新中心点（按 n_points 加权近似）
            try:
                total = last.get('n_points', 1)
                last['lat'] = (last.get('lat', 0) + s.get('lat', 0)) / 2.0
                last['lon'] = (last.get('lon', 0) + s.get('lon', 0)) / 2.0
            except Exception:
                pass
            # emo 用多数
            last['emo'] = _majority_label(pd.Series([last.get('emo', -1), s.get('emo', -1)]))
            last['r'] = max(last.get('r', 0.0), s.get('r', 0.0))
        else:
            merged.append(s.copy())
    return merged


# -------------------------
# 主函数 - FIXED: 修复套娃路径问题
# -------------------------
def detect_stay_points(df: pd.DataFrame,
                       spatial_eps_m: float = 50.0,
                       spatial_min_samples: int = 3,
                       time_gap_threshold: float = 60.0,
                       outputs_dir: str = "outputs",
                       logger=None,
                       max_gap_allowed: float = None,
                       merge_gap_threshold: float = None,
                       use_tqdm: bool = True) -> pd.DataFrame:
    """
    返回汇总 stays_df，同时在 data/ 和 outputs/<ts>/ 下写文件与可视化。
    注意：data/ 下只保留不带时间戳的 stay_points.csv + per-user 文件（覆盖）。
    带时间戳的汇总仅写到 outputs/<ts>/stay_points/

    修复：不再在 outputs_dir 下创建时间戳子目录，假设 outputs_dir 已经是时间戳目录
    """
    # prepare outputs directory - FIXED: 直接使用 outputs_dir，不再创建时间戳子目录
    # 假设 outputs_dir 已经是时间戳目录，如 outputs/20241205_123456
    stay_outputs_dir = os.path.join(outputs_dir, "stay_points")
    os.makedirs(stay_outputs_dir, exist_ok=True)
    os.makedirs("data", exist_ok=True)

    # logger: always write to outputs_dir/run.log
    if logger is None:
        logger = _make_local_logger(outputs_dir, name="detect_stay_points")
    else:
        # if external logger provided, still create a file handler pointing to outputs_dir/run.log
        try:
            if not hasattr(logger, "outputs_dir") or logger.outputs_dir != outputs_dir:
                fh = logging.FileHandler(os.path.join(outputs_dir, "run.log"), mode='a', encoding='utf-8')
                fh.setLevel(logging.DEBUG)
                fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
                logger.addHandler(fh)
                logger.outputs_dir = outputs_dir
        except Exception:
            # 如果 attach 失败，不影响主流程
            pass

    if max_gap_allowed is None:
        max_gap_allowed = max(time_gap_threshold * 2.0, time_gap_threshold)
    if merge_gap_threshold is None:
        merge_gap_threshold = time_gap_threshold

    logger.info("Traj-DBSCAN 停留点检测开始（双重循环版，输出整理）")
    logger.info(
        f"参数: spatial_eps_m={spatial_eps_m}, spatial_min_samples={spatial_min_samples}, time_gap_threshold={time_gap_threshold}s, max_gap_allowed={max_gap_allowed}s, merge_gap_threshold={merge_gap_threshold}s")
    logger.info(f"输出目录: {stay_outputs_dir}")

    if df is None or df.shape[0] == 0:
        logger.warning("输入数据为空，返回空 DataFrame")
        return pd.DataFrame(
            columns=['lat', 'lon', 'st_date', 'en_date', 'st', 'en', 'dura', 'r', 'person_id', 'emo', 'n_points'])

    df2 = df.copy()

    # try epoch first; if median < 1e9, ignore
    df2['epoch_num'] = pd.to_numeric(df2.get('epoch', pd.NA), errors='coerce')
    try:
        med = df2['epoch_num'].dropna().median()
        if pd.notna(med) and med < 1e9:
            logger.info(f"检测到 epoch median={med} (<1e9)，忽略 epoch，使用 time/time_raw 解析")
            df2['epoch_num'] = np.nan
    except Exception:
        pass

    # parse time/time_raw if needed
    if df2['epoch_num'].isna().all():
        time_col = 'time' if 'time' in df2.columns else None
        time_raw_col = 'time_raw' if 'time_raw' in df2.columns else None
        parsed_any = False

        if time_col is not None:
            with _suppress_warnings():
                df2['time_parsed'] = pd.to_datetime(df2[time_col], errors='coerce', infer_datetime_format=True)
            parsed_any = df2['time_parsed'].notna().sum() > 0

            if (df2['time_parsed'].isna().mean() > 0.5) and time_raw_col is not None:
                sample_time_only = df2[time_col].head(200).apply(_looks_like_time_only).sum()
                sample_date_only = df2[time_raw_col].head(200).apply(_looks_like_date_only).sum()
                if sample_time_only > 5 and sample_date_only > 5:
                    logger.info("发现 time 为时分秒且 time_raw 为日期，尝试 time_raw + ' ' + time 组合解析")
                    comb = df2[time_raw_col].astype(str).str.strip() + " " + df2[time_col].astype(str).str.strip()
                    with _suppress_warnings():
                        df2['time_parsed'] = pd.to_datetime(comb, errors='coerce', infer_datetime_format=True)
                    parsed_any = df2['time_parsed'].notna().sum() > 0

            if (df2['time_parsed'].isna().mean() > 0.5) and time_raw_col is not None:
                sample_time_raw_only = df2[time_raw_col].head(200).apply(_looks_like_time_only).sum()
                sample_time_col_date = df2[time_col].head(200).apply(_looks_like_date_only).sum()
                if sample_time_raw_only > 5 and sample_time_col_date > 5:
                    logger.info("发现 time_raw 为时分秒且 time 为日期，尝试 time + ' ' + time_raw 组合解析")
                    comb2 = df2[time_col].astype(str).str.strip() + " " + df2[time_raw_col].astype(str).str.strip()
                    with _suppress_warnings():
                        df2['time_parsed'] = pd.to_datetime(comb2, errors='coerce', infer_datetime_format=True)
                    parsed_any = df2['time_parsed'].notna().sum() > 0

        if (not parsed_any) and time_raw_col is not None:
            with _suppress_warnings():
                df2['time_parsed'] = pd.to_datetime(df2[time_raw_col], errors='coerce', infer_datetime_format=True)
            parsed_any = df2['time_parsed'].notna().sum() > 0

        if 'time_parsed' in df2.columns and df2['time_parsed'].notna().sum() > 0:
            # convert to utc-aware datetime then epoch seconds
            try:
                df2['time_parsed'] = pd.to_datetime(df2['time_parsed'], errors='coerce', utc=True)
                try:
                    df2['epoch_num'] = (df2['time_parsed'].astype('int64') // 10 ** 9).astype(float)
                except Exception:
                    df2['epoch_num'] = df2['time_parsed'].apply(
                        lambda x: float(x.timestamp()) if pd.notna(x) else np.nan)
                logger.info(f"时间解析成功: {df2['time_parsed'].notna().sum()} / {len(df2)}")
            except Exception as e:
                logger.exception(f"time_parsed -> epoch 失败: {e}")
        else:
            logger.warning("时间解析失败（epoch/time/time_raw 均无法解析）。写空输出并返回空 DataFrame。")
            # 写空 data/stay_points.csv 以便主流程继续
            empty_df = pd.DataFrame(
                columns=['lat', 'lon', 'st_date', 'en_date', 'st', 'en', 'dura', 'r', 'person_id', 'emo', 'n_points'])
            empty_path = os.path.join("data", "stay_points.csv")
            empty_df.to_csv(empty_path, index=False, encoding='utf-8-sig')
            logger.info(f"写入空总表: {empty_path}")
            # 也写 outputs 汇总空文件
            out_csv = os.path.join(stay_outputs_dir, f"stay_points_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
            empty_df.to_csv(out_csv, index=False, encoding='utf-8-sig')
            return empty_df

    # if epoch in ms -> convert
    try:
        med2 = df2['epoch_num'].dropna().median()
        if pd.notna(med2) and med2 > 1e12:
            logger.info("检测到 epoch 为毫秒级，自动除以1000")
            df2['epoch_num'] = (df2['epoch_num'] // 1000).astype(float)
    except Exception:
        pass

    # numeric lat/lon
    df2['lat'] = pd.to_numeric(df2.get('lat', pd.Series([np.nan] * len(df2))), errors='coerce')
    df2['lon'] = pd.to_numeric(df2.get('lon', pd.Series([np.nan] * len(df2))), errors='coerce')

    # ensure user_id
    if 'user_id' not in df2.columns:
        if 'person_id' in df2.columns:
            df2['user_id'] = df2['person_id'].astype(str)
            logger.warning("使用 person_id 作为 user_id")
        else:
            logger.error("缺少 user_id 列，无法进行停留点检测")
            raise ValueError("缺少 user_id 列")

    df2['person_id'] = df2['user_id'].astype(str)
    if 'emo' not in df2.columns:
        df2['emo'] = -1

    # diagnostics
    users = list(df2['person_id'].unique())
    logger.info(f"检测到用户数: {len(users)}，总点数: {len(df2)}")

    all_results = []

    total_users = len(users)
    # 用户循环（文本进度 + 内层 day tqdm）
    for u_idx, person in enumerate(users, start=1):
        logger.info(f"[用户进度] 正在处理 user {u_idx}/{total_users}: {person}")
        user_df = df2[df2['person_id'] == person].copy()

        # ensure time_parsed exists
        if 'time_parsed' not in user_df.columns or user_df['time_parsed'].isna().all():
            try:
                user_df['time_parsed'] = pd.to_datetime(user_df['epoch_num'], unit='s', errors='coerce', utc=True)
            except Exception:
                user_df['time_parsed'] = user_df['epoch_num'].apply(
                    lambda x: pd.to_datetime(x, unit='s', utc=True) if pd.notna(x) else pd.NaT)

        # filter invalid
        user_df['lat'] = pd.to_numeric(user_df['lat'], errors='coerce')
        user_df['lon'] = pd.to_numeric(user_df['lon'], errors='coerce')
        user_df = user_df[np.isfinite(user_df['lat']) & np.isfinite(user_df['lon']) & np.isfinite(user_df['epoch_num'])]
        if user_df.empty:
            logger.info(f" user {person} 无有效点，跳过")
            # write empty per-user file
            pd.DataFrame(columns=['lat', 'lon', 'st_date', 'en_date', 'st', 'en', 'dura', 'r', 'person_id', 'emo',
                                  'n_points']).to_csv(
                os.path.join("data", f"stay_points_{person}.csv"), index=False, encoding='utf-8-sig')
            continue

        # split by date
        user_df['date'] = pd.to_datetime(user_df['time_parsed'], errors='coerce').dt.date
        days = sorted(user_df['date'].dropna().unique())
        if not days:
            days = [None]

        per_user_results = []

        # day-level iterator (tqdm optional)
        day_iter = days if not use_tqdm else tqdm(days, desc=f"user {person}", unit="day", position=1, leave=False)

        for day in day_iter:
            if day is None:
                day_df = user_df.copy()
            else:
                day_df = user_df[user_df['date'] == day].copy()

            if len(day_df) < spatial_min_samples:
                continue

            # dedup by lat/lon/epoch_num
            day_df = day_df.drop_duplicates(subset=['lat', 'lon', 'epoch_num']).reset_index(drop=True)
            if day_df.shape[0] < spatial_min_samples:
                continue

            xy = _ll_to_xy(day_df['lat'].values, day_df['lon'].values)
            if not np.isfinite(xy).all():
                logger.warning(f"  user {person} day {day} 坐标包含非有限值，跳过")
                continue

            # run DBSCAN
            try:
                db = DBSCAN(eps=spatial_eps_m, min_samples=spatial_min_samples, metric='euclidean', n_jobs=1)
                labels = db.fit_predict(xy.astype(float))
            except Exception as e:
                logger.exception(f"  DBSCAN 在 user {person} day {day} 出错: {e}")
                continue

            day_df['spatial_cluster'] = labels
            cluster_ids = [c for c in np.unique(labels) if c != -1]
            logger.debug(f"  user {person} day {day}: 点数={len(day_df)}, spatial clusters={len(cluster_ids)}")

            # 每个 cluster 做时间分段并判定停留
            for cid in cluster_ids:
                sub = day_df[day_df['spatial_cluster'] == cid].sort_values('epoch_num').reset_index(drop=True)
                if len(sub) < spatial_min_samples:
                    continue

                times = sub['epoch_num'].astype(float).values
                if len(times) > 1:
                    gaps = times[1:] - times[:-1]
                    big_gap_idxs = np.where(gaps > max_gap_allowed)[0]
                else:
                    big_gap_idxs = np.array([])

                seg_boundaries = []
                start = 0
                for bi in big_gap_idxs:
                    seg_boundaries.append((start, bi))
                    start = bi + 1
                seg_boundaries.append((start, len(sub) - 1))

                for (s_idx, e_idx) in seg_boundaries:
                    seg = sub.loc[s_idx:e_idx].reset_index(drop=True)
                    if len(seg) < spatial_min_samples:
                        continue
                    st_epoch = float(seg.at[0, 'epoch_num'])
                    en_epoch = float(seg.at[len(seg) - 1, 'epoch_num'])
                    dura = en_epoch - st_epoch
                    if dura >= time_gap_threshold and len(seg) >= spatial_min_samples:
                        lat_mean = float(seg['lat'].astype(float).mean())
                        lon_mean = float(seg['lon'].astype(float).mean())
                        try:
                            r = max([haversine(lat_mean, lon_mean, float(rr['lat']), float(rr['lon'])) for _, rr in
                                     seg.iterrows()]) if len(seg) > 0 else 0.0
                        except Exception:
                            r = 0.0
                        emo_label = _majority_label(seg['emo'])
                        try:
                            st_str = pd.to_datetime(st_epoch, unit='s', utc=True).strftime("%Y/%m/%d %H:%M")
                            en_str = pd.to_datetime(en_epoch, unit='s', utc=True).strftime("%Y/%m/%d %H:%M")
                        except Exception:
                            st_str = str(st_epoch)
                            en_str = str(en_epoch)

                        per_user_results.append({
                            'lat': lat_mean,
                            'lon': lon_mean,
                            'st_date': st_str,
                            'en_date': en_str,
                            'st': float(st_epoch),
                            'en': float(en_epoch),
                            'dura': float(dura),
                            'r': float(r),
                            'person_id': person,
                            'emo': emo_label,
                            'n_points': int(len(seg)),
                            'date': day
                        })

            # per day visualization: 原始轨迹 + 该日检测到的停留点（如果有）
            try:
                day_points = per_user_results.copy()
                # filter for this day
                day_sp = [r for r in day_points if r.get('date') == day]
                if day_df.shape[0] > 0:
                    fig_dir = os.path.join(stay_outputs_dir, str(person))
                    os.makedirs(fig_dir, exist_ok=True)
                    plt.figure(figsize=(6, 6))
                    plt.plot(day_df['lon'].values, day_df['lat'].values, marker='.', linewidth=0.5, markersize=2,
                             label='trajectory')
                    if len(day_sp) > 0:
                        s_lons = [p['lon'] for p in day_sp]
                        s_lats = [p['lat'] for p in day_sp]
                        plt.scatter(s_lons, s_lats, s=40, marker='o', label='stay_points', edgecolors='k')
                        for i, p in enumerate(day_sp):
                            plt.text(p['lon'], p['lat'], f"{i}", fontsize=6)
                    plt.xlabel('lon');
                    plt.ylabel('lat');
                    plt.title(f"user {person} day {day}")
                    plt.legend(fontsize=6)
                    fig_path = os.path.join(fig_dir, f"{day}.png")
                    plt.savefig(fig_path, dpi=200, bbox_inches='tight')
                    plt.close()
            except Exception:
                logger.exception(f"  user {person} day {day} 可视化失败")

        # per user done: merge close segments
        if per_user_results:
            merged = _merge_close_segments(per_user_results, merge_gap_threshold, spatial_eps_m)
            # drop temp 'date' column for storage
            for m in merged:
                if 'date' in m:
                    m.pop('date', None)
            per_user_df = pd.DataFrame(merged, columns=['lat', 'lon', 'st_date', 'en_date', 'st', 'en', 'dura', 'r',
                                                        'person_id', 'emo', 'n_points'])
            # save per-user file (overwrite)
            try:
                p_full = os.path.join("data", f"stay_points_{person}.csv")
                per_user_df.to_csv(p_full, index=False, encoding='utf-8-sig')
                logger.info(f"  已为 user {person} 保存 {len(per_user_df)} 个停留点到 {p_full}")
            except Exception:
                logger.exception(f"  写入 user {person} 文件失败")
            # add to global list
            all_results.extend(per_user_df.to_dict(orient='records'))
        else:
            logger.info(f"  user {person} 未发现停留点，写入空文件")
            empty_user_df = pd.DataFrame(
                columns=['lat', 'lon', 'st_date', 'en_date', 'st', 'en', 'dura', 'r', 'person_id', 'emo', 'n_points'])
            empty_user_df.to_csv(os.path.join("data", f"stay_points_{person}.csv"), index=False, encoding='utf-8-sig')

    # 汇总写入 data/stay_points.csv（覆盖式，总表）
    if all_results:
        stays_df = pd.DataFrame(all_results,
                                columns=['lat', 'lon', 'st_date', 'en_date', 'st', 'en', 'dura', 'r', 'person_id',
                                         'emo', 'n_points'])
    else:
        stays_df = pd.DataFrame(
            columns=['lat', 'lon', 'st_date', 'en_date', 'st', 'en', 'dura', 'r', 'person_id', 'emo', 'n_points'])

    # write total to data/stay_points.csv (no timestamp)
    try:
        stays_df.to_csv(os.path.join("data", "stay_points.csv"), index=False, encoding='utf-8-sig')
        logger.info(f"已写总表 data/stay_points.csv (共 {len(stays_df)} 条)")
    except Exception:
        logger.exception("写 data/stay_points.csv 失败")

    # also save timestamped summary into stay_outputs_dir (ONLY outputs)
    try:
        ts_out = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_csv = os.path.join(stay_outputs_dir, f"stay_points_{ts_out}.csv")
        stays_df.to_csv(out_csv, index=False, encoding='utf-8-sig')
        logger.info(f"汇总停留点已保存: {out_csv}")
    except Exception:
        logger.exception("写 outputs 汇总 CSV 失败")

    # overall visualization: all stays
    try:
        plt.figure(figsize=(8, 6))
        if not stays_df.empty:
            plt.scatter(stays_df['lon'], stays_df['lat'], s=10, alpha=0.7)
        plt.xlabel("lon");
        plt.ylabel("lat");
        plt.title("Stay Points Overview")
        fig_over = os.path.join(stay_outputs_dir, "stay_points_overview.png")
        plt.savefig(fig_over, dpi=200, bbox_inches='tight')
        plt.close()
        logger.info(f"停留点总览图已保存: {fig_over}")
    except Exception:
        logger.exception("生成总览图失败")

    logger.info("停留点检测与输出整理完成")
    return stays_df


def load_or_detect_stay_points(traj_df, outputs_base, logger):
    """加载或检测停留点"""
    stay_cache = None
    if os.path.exists(os.path.join("data", "stay_points.csv")):
        stay_cache = os.path.join("data", "stay_points.csv")
    else:
        for fn in os.listdir("data"):
            if fn.startswith("stay_points_") and fn.endswith(".csv"):
                stay_cache = os.path.join("data", fn)
                break

    stay_df = pd.DataFrame()
    if stay_cache is not None and os.path.getsize(stay_cache) > 0:
        logger.info(f"检测到已有停留点缓存文件：{stay_cache}，直接加载。")
        stay_df = pd.read_csv(stay_cache)
        if 'person_id' not in stay_df.columns and 'user_id' in stay_df.columns:
            stay_df = stay_df.rename(columns={'user_id': 'person_id'})

        # 尝试设置 logger.outputs_dir 指向最近的 timestamped outputs 目录
        try:
            candidate = find_latest_outputs_dir(outputs_base)
            if candidate:
                logger.outputs_dir = candidate
                logger.info(f"设置 outputs_dir 为最近发现的目录: {candidate}")
            else:
                logger.outputs_dir = outputs_base
                logger.info(f"使用传入的 outputs_dir: {outputs_base}")
        except Exception:
            logger.exception("设置 outputs_dir 时发生异常（忽略并继续）")
    else:
        logger.info("未检测到缓存文件，调用 detect_stay_points 进行检测 ...")
        stay_df = detect_stay_points(traj_df, outputs_dir=outputs_base, logger=logger, use_tqdm=True)
        logger.info("detect_stay_points 已完成")
        outputs_ts_candidate = getattr(logger, "outputs_dir", None)
        if not outputs_ts_candidate:
            logger.outputs_dir = outputs_base

    return stay_df
# EOF