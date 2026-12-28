import os
import math
from itertools import combinations
from collections import defaultdict, Counter
from datetime import datetime

import pandas as pd
import numpy as np


# ===============================
# 工具函数
# ===============================

def haversine(lon1, lat1, lon2, lat2):
    R = 6371000
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def time_overlap(a_start, a_end, b_start, b_end):
    return max(a_start, b_start) < min(a_end, b_end)


def ts_to_str(ts):
    dt = datetime.fromtimestamp(int(ts))
    return f"{dt.year}/{dt.month}/{dt.day} {dt.hour}:{dt.minute:02d}"


def majority_vote(values):
    cnt = Counter(values)
    most = cnt.most_common()
    if len(most) == 0:
        return None
    if len(most) == 1 or most[0][1] > most[1][1]:
        return most[0][0]
    return int(np.mean([v for v, c in most if c == most[0][1]]))


# ===============================
# 1. 社交活动发现（>=2 人）
# ===============================

def discover_social_activities(stays, spatial_thresh=50):
    activities = []
    activity_id = 0

    stays = stays.sort_values("st").reset_index(drop=True)

    for i in range(len(stays)):
        s1 = stays.iloc[i]

        participants = [s1["person_id"]]
        emos = [s1["emo"]]
        start = s1["st"]
        end = s1["en"]
        lat, lon = s1["lat"], s1["lon"]
        poi_id = s1["poi_id"]

        for j in range(i + 1, len(stays)):
            s2 = stays.iloc[j]

            if s1["person_id"] == s2["person_id"]:
                continue
            if not time_overlap(start, end, s2["st"], s2["en"]):
                continue
            if haversine(lon, lat, s2["lon"], s2["lat"]) > spatial_thresh:
                continue

            participants.append(s2["person_id"])
            emos.append(s2["emo"])
            start = min(start, s2["st"])
            end = max(end, s2["en"])

        if len(set(participants)) >= 2:
            activities.append({
                "activity_id": activity_id,
                "participants": sorted(set(participants)),
                "start_ts": start,
                "end_ts": end,
                "duration": end - start,
                "poi_id": poi_id,
                "participant_count": len(set(participants)),
                "emo": majority_vote(emos),
                "sa_type": f"SA_{len(set(participants))}"
            })
            activity_id += 1

    return pd.DataFrame(activities)


# ===============================
# 2. 单人停留 → SA_1
# ===============================

def build_single_person_sa(stays):
    records = []

    for _, row in stays.iterrows():
        records.append({
            "person_id": row["person_id"],
            "participants": [row["person_id"]],
            "start_ts": row["st"],
            "end_ts": row["en"],
            "duration": row["en"] - row["st"],
            "poi_id": row["poi_id"],
            "participant_count": 1,
            "emo": row["emo"],
            "sa_type": "SA_1"
        })

    return pd.DataFrame(records)


# ===============================
# 3. 社交图
# ===============================

def build_social_graph(activity_df):
    edge_weights = defaultdict(float)

    for _, row in activity_df.iterrows():
        users = row["participants"]
        if len(users) < 2:
            continue
        w = 1 / (1 + math.exp(-row["participant_count"]))
        for u, v in combinations(users, 2):
            edge_weights[(u, v)] += w
            edge_weights[(v, u)] += w

    return pd.DataFrame([
        {"source": u, "target": v, "weight": round(w, 4)}
        for (u, v), w in edge_weights.items()
    ])


# ===============================
# 4. 构建连续 SA 序列
# ===============================

def build_continuous_patterns(sa_df):
    records = []

    for _, row in sa_df.iterrows():
        for u in row["participants"]:
            records.append({
                "person_id": u,
                "sa_type": row["sa_type"],
                "start_time": ts_to_str(row["start_ts"]),
                "end_time": ts_to_str(row["end_ts"]),
                "duration": int(row["duration"]),
                "poi_id": row["poi_id"],
                "participants": row["participant_count"],
                "emo": row["emo"]
            })

    df = pd.DataFrame(records)
    return df.sort_values(["person_id", "start_time"]).reset_index(drop=True)


# ===============================
# 5. 主流程
# ===============================

def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(root, "data")

    stays = pd.read_csv(os.path.join(data_dir, "stay_points.csv"))

    # 社交活动
    social_sa = discover_social_activities(stays)

    # 单人行为
    solo_sa = build_single_person_sa(stays)

    # 合并
    all_sa = pd.concat([social_sa, solo_sa], ignore_index=True)

    # 社交图（只用社交 SA）
    social_graph = build_social_graph(social_sa)

    # 连续行为序列
    pattern_df = build_continuous_patterns(all_sa)

    # 输出
    social_graph.to_excel(os.path.join(data_dir, "social_graph.xlsx"), index=False)
    pattern_df.to_excel(os.path.join(data_dir, "social_pattern.xlsx"), index=False)

    print("✅ 情绪 + 连续 SA 序列 构建完成")
    print(f"SA 总数: {len(all_sa)}")
    print(f"社交边数: {len(social_graph)}")


if __name__ == "__main__":
    main()
