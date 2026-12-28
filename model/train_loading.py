# model/train_loading.py
import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def load_graph(pkl_path):
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


class EmotionDataset(Dataset):
    """
    一个样本 = 一个 stay / 时间片
    """
    def __init__(
        self,
        stays_df,
        social_graph,
        interaction_graph,
        knowledge_graph,
        scale="short"
    ):
        self.df = stays_df.copy()
        self.scale = scale

        self.social_graph = social_graph
        self.inter_graph = interaction_graph
        self.kg = knowledge_graph

        # 多尺度窗口（秒）
        self.windows = {
            "short": 30 * 60,
            "mid":   3 * 60 * 60,
            "long":  24 * 60 * 60
        }

    def __len__(self):
        return len(self.df)

    def _get_spatial_feat(self, row):
        # lat, lon, duration, radius, poi_distance
        return torch.tensor([
            row["lat"], row["lon"],
            row["dura"], row["r"],
            row["poi_distance_m"]
        ], dtype=torch.float)

    def _get_social_feat(self, uid):
        # 社会图节点 embedding（degree + entropy）
        if uid in self.social_graph:
            deg = self.social_graph.degree(uid)
        else:
            deg = 0
        return torch.tensor([deg], dtype=torch.float)

    def _get_interaction_feat(self, uid):
        if self.inter_graph and uid in self.inter_graph:
            deg = self.inter_graph.degree(uid)
        else:
            deg = 0
        return torch.tensor([deg], dtype=torch.float)

    def _get_kg_feat(self, uid):
        # KG 作为可学习 embedding 的索引
        return torch.tensor([hash(f"U_{uid}") % 10000], dtype=torch.long)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        uid = row["person_id"]

        return {
            "x_spatial": self._get_spatial_feat(row),
            "x_social": self._get_social_feat(uid),
            "x_inter": self._get_interaction_feat(uid),
            "kg_node": self._get_kg_feat(uid),
            "label": torch.tensor(row["emo"] - 1, dtype=torch.long)
        }


def build_datasets(stays_df, graphs, test_ratio=0.2):
    from sklearn.model_selection import train_test_split

    train_df, test_df = train_test_split(
        stays_df, test_size=test_ratio, random_state=42, stratify=stays_df["emo"]
    )

    datasets = {}
    for scale in ["short", "mid", "long"]:
        datasets[f"train_{scale}"] = EmotionDataset(
            train_df,
            graphs["social"],
            graphs["interaction"],
            graphs["kg"],
            scale
        )
        datasets[f"test_{scale}"] = EmotionDataset(
            test_df,
            graphs["social"],
            graphs["interaction"],
            graphs["kg"],
            scale
        )
    return datasets
