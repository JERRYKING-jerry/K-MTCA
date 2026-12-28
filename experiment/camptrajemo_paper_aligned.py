"""End-to-end CampTrajEmo implementation aligned with the supplied manuscript.

The script deliberately keeps the data outside the repository.  It accepts a
private directory containing the preprocessed CampTrajEmo workbooks and writes
release-coded metrics, predictions, split manifests, and a temporal audit to an
output directory.  No workbook or private identifier is required by the
package itself.

The implementation follows the paper protocol:

* three stay-level channels for spatiotemporal behaviour, functional place, and
  reported interaction context;
* tri-channel self/cross co-attention;
* nested 8-hour, 24-hour, and 7-day aggregation;
* a typed user/POI/time/group graph with relation-aware message passing;
* focal classification loss plus a TransE-style graph regularizer;
* five repeated known-user 8:1:1 splits, participant-disjoint five-fold CV, and
  leave-one-participant-out CV.

The private data adapter accepts the workbook layout used by the repository's
previous experiments.  Raw GPS can be converted to ``stay_points.xlsx`` with
the existing preprocessing modules before invoking this script.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

# ``python experiment/script.py`` does not automatically add the repository
# root to ``sys.path``.  Keep the command usable from the documented checkout
# without requiring an editable install first.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kmtca import FocalLoss, KMTCA, transe_margin_loss


CHANNELS = ("spatiotemporal", "social_semantic", "interaction")
SCALE_NAMES = ("short", "medium", "long")
RELATION_NAMES = ("user_visits_poi", "poi_cooccurs_poi", "user_belongs_group", "poi_occurs_time")
LABEL_NAMES = ("negative", "neutral", "positive")
PAPER_PARTICIPANTS = 15


def _norm_id(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "null"}:
        return ""
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except Exception:
        pass
    return text


def _norm_poi(value: object) -> str:
    value = _norm_id(value)
    if not value:
        return ""
    return value if value.startswith("P_") else f"P_{value}"


def _epoch_seconds(value: object) -> Optional[float]:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return number / 1000.0 if number > 1e12 else number
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return float(parsed.timestamp())


def _as_float(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except Exception:
        return default


def _find_col(frame: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    lower = {str(col).lower(): col for col in frame.columns}
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def _parse_partners(value: object, owner: str) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        values = list(value)
    else:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "null", "0"}:
            return []
        values = text.replace("[", "").replace("]", "").replace("'", "").replace('"', "").replace(";", ",").split(",")
    partners = []
    for item in values:
        partner = _norm_id(item)
        if partner and partner != owner and partner not in partners:
            partners.append(partner)
    return partners


def _release_code(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class FeatureLayout:
    users: Tuple[str, ...]
    categories: Tuple[str, ...]

    @property
    def user_index(self) -> Dict[str, int]:
        return {value: index for index, value in enumerate(self.users)}

    @property
    def category_index(self) -> Dict[str, int]:
        return {value: index for index, value in enumerate(self.categories)}

    @property
    def user_width(self) -> int:
        return len(self.users)

    @property
    def category_width(self) -> int:
        return len(self.categories)

    @property
    def spatiotemporal_dim(self) -> int:
        return 10 + self.user_width

    @property
    def place_dim(self) -> int:
        return 1 + self.category_width

    @property
    def interaction_dim(self) -> int:
        return 4 + self.user_width


@dataclass
class PaperSample:
    sample_id: str
    user_id: str
    label: int
    prompt_time: float
    channels: Dict[str, np.ndarray]
    valid_mask: np.ndarray
    scale_masks: Dict[str, np.ndarray]
    history_pois: List[str]
    history_times: List[float]


@dataclass
class GraphSpec:
    node2idx: Dict[str, int]
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    positive_triples: torch.Tensor
    node_features: nn.Parameter
    event_nodes: List[np.ndarray]
    diagnostics: Dict[str, int]


def _read_optional(data_dir: Path, names: Sequence[str]) -> pd.DataFrame:
    for name in names:
        path = data_dir / name
        if path.exists():
            return pd.read_excel(path)
    return pd.DataFrame()


def _load_category_map(data_dir: Path, stay: pd.DataFrame) -> Dict[str, str]:
    poi_frame = _read_optional(data_dir, ("poi_categories.xlsx", "poi.xlsx", "POI_data.xlsx", "poi_data.xlsx"))
    if poi_frame.empty:
        poi_frame = stay
    id_col = _find_col(poi_frame, ("poi_id", "id", "poi", "PA_i"))
    cat_col = _find_col(poi_frame, ("category", "poi_category", "type", "label", "name"))
    if id_col is None or cat_col is None:
        return {}
    result: Dict[str, str] = {}
    for _, row in poi_frame.iterrows():
        poi = _norm_poi(row.get(id_col))
        category = _norm_id(row.get(cat_col)) or "UNK"
        if poi:
            result[poi] = category
    return result


def _load_stays(data_dir: Path) -> Tuple[pd.DataFrame, str, str, str]:
    path = data_dir / "stay_points.xlsx"
    if not path.exists():
        raise FileNotFoundError(f"Missing private input {path}")
    frame = pd.read_excel(path).copy()
    user_col = _find_col(frame, ("person_id", "user_id", "uid"))
    start_col = _find_col(frame, ("st", "st_date", "start_time", "start", "timestamp", "time"))
    end_col = _find_col(frame, ("en", "en_date", "end_time", "end", "timestamp", "time"))
    label_col = _find_col(frame, ("emo", "emotion", "label", "y"))
    if user_col is None or start_col is None or end_col is None or label_col is None:
        raise ValueError("stay_points.xlsx needs user, start, end, and emotion columns")
    frame["__user"] = frame[user_col].map(_norm_id)
    frame["__poi"] = frame.get("poi_id", pd.Series([""] * len(frame))).map(_norm_poi)
    frame["__start"] = frame[start_col].map(_epoch_seconds)
    frame["__end"] = frame[end_col].map(_epoch_seconds)
    frame["__label"] = pd.to_numeric(frame[label_col], errors="coerce")
    frame = frame.dropna(subset=["__start", "__end", "__label"])
    frame["__label"] = frame["__label"].astype(int)
    if set(frame["__label"].unique()).issubset({1, 2, 3}):
        frame["__label"] -= 1
    frame = frame[frame["__label"].isin([0, 1, 2])]
    frame = frame[frame["__user"].ne("")].sort_values(["__user", "__end"]).reset_index(drop=True)
    return frame, "__user", "__start", "__end"


def _prepare_social_pattern(data_dir: Path) -> pd.DataFrame:
    frame = _read_optional(data_dir, ("social_pattern.xlsx",))
    if frame.empty:
        return frame
    user_col = _find_col(frame, ("person_id", "user_id", "uid"))
    end_col = _find_col(frame, ("end_time", "end", "en_date", "time"))
    start_col = _find_col(frame, ("start_time", "start", "st_date"))
    frame["__user"] = frame[user_col].map(_norm_id) if user_col else ""
    frame["__end"] = frame[end_col].map(_epoch_seconds) if end_col else np.nan
    frame["__start"] = frame[start_col].map(_epoch_seconds) if start_col else frame["__end"]
    return frame


def _interaction_features(
    social: pd.DataFrame,
    user_id: str,
    start_time: float,
    end_time: float,
    layout: FeatureLayout,
) -> np.ndarray:
    stats = np.zeros(4, dtype=np.float32)
    partner_vector = np.zeros(layout.user_width, dtype=np.float32)
    if social.empty:
        return np.concatenate([stats, partner_vector])
    rows = social[(social["__user"] == user_id) & (social["__end"] <= end_time)]
    if "__start" in rows:
        rows = rows[rows["__start"].fillna(rows["__end"]) <= end_time]
    if rows.empty:
        return np.concatenate([stats, partner_vector])
    duration_col = _find_col(rows, ("duration", "dura"))
    participants_col = _find_col(rows, ("participants", "num_participants", "n_participants"))
    partner_col = _find_col(rows, ("partners", "partner_ids", "person_ids", "social", "partner"))
    counts: List[float] = []
    durations: List[float] = []
    partners: List[str] = []
    for _, row in rows.iterrows():
        counts.append(_as_float(row.get(participants_col), 0.0) if participants_col else 0.0)
        durations.append(_as_float(row.get(duration_col), 0.0) if duration_col else 0.0)
        if partner_col:
            partners.extend(_parse_partners(row.get(partner_col), user_id))
    unique_partners = sorted(set(partners))
    if unique_partners:
        probability = 1.0 / len(unique_partners)
        entropy = -len(unique_partners) * probability * math.log(probability + 1e-8)
    else:
        entropy = math.log(max(max(counts, default=0.0), 1.0))
    stats[:] = [entropy, float(np.mean(durations) if durations else 0.0), float(np.mean(counts) if counts else 0.0), float(len(rows))]
    user_index = layout.user_index
    for partner in unique_partners:
        if partner in user_index:
            partner_vector[user_index[partner]] = 1.0 / len(unique_partners)
    return np.concatenate([stats, partner_vector]).astype(np.float32)


def _stay_channel_features(row: pd.Series, layout: FeatureLayout, category_map: Mapping[str, str]) -> Tuple[np.ndarray, np.ndarray, str]:
    poi = _norm_poi(row.get("__poi"))
    category = category_map.get(poi, "UNK")
    category_index = layout.category_index
    user_index = layout.user_index
    start_time = float(row["__start"])
    dt = pd.Timestamp.utcfromtimestamp(start_time)
    hour = dt.hour + dt.minute / 60.0
    weekday = dt.weekday()
    sp = np.array(
        [
            _as_float(row.get("lat")),
            _as_float(row.get("lon")),
            _as_float(row.get("dura", row.get("duration"))),
            _as_float(row.get("r", row.get("radius"))),
            _as_float(row.get("n_points")),
            _as_float(row.get("poi_distance_m")),
            math.sin(2.0 * math.pi * hour / 24.0),
            math.cos(2.0 * math.pi * hour / 24.0),
            math.sin(2.0 * math.pi * weekday / 7.0),
            math.cos(2.0 * math.pi * weekday / 7.0),
        ],
        dtype=np.float32,
    )
    user_one_hot = np.zeros(layout.user_width, dtype=np.float32)
    owner = _norm_id(row.get("__user"))
    if owner in user_index:
        user_one_hot[user_index[owner]] = 1.0
    place = np.zeros(layout.place_dim, dtype=np.float32)
    place[0] = 0.0 if category == "UNK" else 1.0
    if category in category_index:
        place[1 + category_index[category]] = 1.0
    return np.concatenate([sp, user_one_hot]), place, poi


def build_samples(data_dir: Path, max_stays: int = 64) -> Tuple[List[PaperSample], FeatureLayout]:
    stays, _, _, _ = _load_stays(data_dir)
    social = _prepare_social_pattern(data_dir)
    category_map = _load_category_map(data_dir, stays)
    users = tuple(sorted(str(value) for value in stays["__user"].unique() if value))
    categories = tuple(sorted(set(category_map.values()) | {"UNK"}))
    layout = FeatureLayout(users=users, categories=categories)
    samples: List[PaperSample] = []
    for raw_index, target in stays.iterrows():
        user_id = str(target["__user"])
        prompt_time = float(target["__start"])
        history = stays[(stays["__user"] == user_id) & (stays["__end"] < prompt_time)].copy()
        history = history.sort_values("__end").tail(max_stays)
        sp_rows: List[np.ndarray] = []
        place_rows: List[np.ndarray] = []
        interaction_rows: List[np.ndarray] = []
        history_pois: List[str] = []
        history_times: List[float] = []
        for _, row in history.iterrows():
            sp, place, poi = _stay_channel_features(row, layout, category_map)
            inter = _interaction_features(social, user_id, float(row["__start"]), float(row["__end"]), layout)
            sp_rows.append(sp)
            place_rows.append(place)
            interaction_rows.append(inter)
            history_pois.append(poi)
            history_times.append(float(row["__end"]))
        valid = np.zeros(max_stays, dtype=bool)
        channels = {
            "spatiotemporal": np.zeros((max_stays, layout.spatiotemporal_dim), dtype=np.float32),
            "social_semantic": np.zeros((max_stays, layout.place_dim), dtype=np.float32),
            "interaction": np.zeros((max_stays, layout.interaction_dim), dtype=np.float32),
        }
        count = min(len(sp_rows), max_stays)
        if count:
            start = max_stays - count
            valid[start:] = True
            channels["spatiotemporal"][start:] = np.stack(sp_rows[-count:])
            channels["social_semantic"][start:] = np.stack(place_rows[-count:])
            channels["interaction"][start:] = np.stack(interaction_rows[-count:])
            history_times = history_times[-count:]
            history_pois = history_pois[-count:]
        else:
            history_times = []
            history_pois = []
        times = np.asarray(history_times, dtype=np.float64)
        scale_masks = {}
        for name, seconds in (("short", 8 * 3600), ("medium", 24 * 3600), ("long", 7 * 24 * 3600)):
            mask = np.zeros(max_stays, dtype=bool)
            if len(times):
                mask[-len(times):] = (times >= prompt_time - seconds) & (times <= prompt_time)
            scale_masks[name] = mask
        sample_id = str(target.get("index", raw_index))
        samples.append(
            PaperSample(
                sample_id=f"{user_id}_{sample_id}",
                user_id=user_id,
                label=int(target["__label"]),
                prompt_time=prompt_time,
                channels=channels,
                valid_mask=valid,
                scale_masks=scale_masks,
                history_pois=history_pois,
                history_times=history_times,
            )
        )
    if not samples:
        raise ValueError("No valid pre-prompt samples were built from stay_points.xlsx")
    return samples, layout


def _clone_samples(samples: Sequence[PaperSample]) -> List[PaperSample]:
    return [
        PaperSample(
            sample_id=item.sample_id,
            user_id=item.user_id,
            label=item.label,
            prompt_time=item.prompt_time,
            channels={name: values.copy() for name, values in item.channels.items()},
            valid_mask=item.valid_mask.copy(),
            scale_masks={name: values.copy() for name, values in item.scale_masks.items()},
            history_pois=list(item.history_pois),
            history_times=list(item.history_times),
        )
        for item in samples
    ]


def apply_protocol_cues(
    samples: Sequence[PaperSample],
    layout: FeatureLayout,
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    test_idx: Sequence[int],
    mode: str,
    participant_disjoint: bool,
    seed: int,
) -> List[PaperSample]:
    result = _clone_samples(samples)
    affected = list(range(len(result)))
    if participant_disjoint:
        for index in test_idx:
            # A held-out participant has no learned user embedding or user KG
            # node.  Shared POI, time, and category evidence remains available.
            result[index].channels["spatiotemporal"][:, 10:] = 0.0
            result[index].channels["interaction"][:, 4:] = 0.0
    user_slice = slice(10, 10 + layout.user_width)
    partner_slice = slice(4, 4 + layout.user_width)
    for index in affected:
        sample = result[index]
        if mode in {"situation_only", "both_randomized"}:
            sample.channels["spatiotemporal"][:, 0:2] = 0.0
            sample.channels["spatiotemporal"][:, user_slice] = 0.0
            sample.channels["interaction"][:, partner_slice] = 0.0
        if mode in {"identity_only", "both_randomized"}:
            sample.channels["social_semantic"][:, :] = 0.0
            sample.channels["interaction"][:, 0:4] = 0.0
    if mode == "identity_only":
        # Permute the context channels within each split without using labels.
        rng = np.random.default_rng(seed)
        for subset in (list(train_idx), list(val_idx), list(test_idx)):
            if len(subset) < 2:
                continue
            perm = rng.permutation(subset)
            place_snapshot = {index: result[index].channels["social_semantic"].copy() for index in subset}
            interaction_snapshot = {index: result[index].channels["interaction"][:, 0:4].copy() for index in subset}
            for target, source in zip(subset, perm):
                result[target].channels["social_semantic"] = place_snapshot[int(source)].copy()
                result[target].channels["interaction"][:, 0:4] = interaction_snapshot[int(source)].copy()
    return result


def fit_scaler(samples: Sequence[PaperSample], train_idx: Sequence[int]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    scaler: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for channel in CHANNELS:
        values = []
        for index in train_idx:
            item = samples[index]
            if item.valid_mask.any():
                values.append(item.channels[channel][item.valid_mask])
        if values:
            joined = np.concatenate(values, axis=0).astype(np.float32)
            mean = joined.mean(axis=0)
            std = joined.std(axis=0)
            std[std < 1e-6] = 1.0
        else:
            width = samples[0].channels[channel].shape[-1]
            mean = np.zeros(width, dtype=np.float32)
            std = np.ones(width, dtype=np.float32)
        scaler[channel] = (mean, std)
    return scaler


def transform_samples(samples: Sequence[PaperSample], scaler: Mapping[str, Tuple[np.ndarray, np.ndarray]]) -> List[PaperSample]:
    result = _clone_samples(samples)
    for sample in result:
        for channel in CHANNELS:
            mean, std = scaler[channel]
            sample.channels[channel] = ((sample.channels[channel] - mean) / std).astype(np.float32)
    return result


def _social_groups(data_dir: Path, users: Iterable[str]) -> List[List[str]]:
    user_set = set(users)
    frame = _read_optional(data_dir, ("social_graph.xlsx",))
    adjacency: Dict[str, set[str]] = {user: set() for user in user_set}
    if not frame.empty:
        source_col = _find_col(frame, ("source", "user_id", "u"))
        target_col = _find_col(frame, ("target", "person_id", "v"))
        if source_col and target_col:
            for _, row in frame.iterrows():
                source, target = _norm_id(row.get(source_col)), _norm_id(row.get(target_col))
                if source in user_set and target in user_set:
                    adjacency[source].add(target)
                    adjacency[target].add(source)
    groups: List[List[str]] = []
    unseen = set(user_set)
    while unseen:
        root = sorted(unseen)[0]
        unseen.remove(root)
        stack = [root]
        component = [root]
        while stack:
            current = stack.pop()
            for neighbour in adjacency[current]:
                if neighbour in unseen:
                    unseen.remove(neighbour)
                    stack.append(neighbour)
                    component.append(neighbour)
        groups.append(sorted(component))
    return groups


def _add_edge(edges: List[Tuple[int, int, int]], node2idx: Mapping[str, int], head: str, relation: int, tail: str) -> None:
    if head in node2idx and tail in node2idx:
        edges.append((node2idx[head], relation, node2idx[tail]))


def build_graph(
    samples: Sequence[PaperSample],
    train_idx: Sequence[int],
    data_dir: Path,
    hidden_dim: int,
    allow_user_nodes: bool,
    max_event_nodes: int = 32,
) -> GraphSpec:
    train_users = sorted({samples[index].user_id for index in train_idx})
    node_names = ["dummy:0"]
    if allow_user_nodes:
        node_names.extend(f"user:{user}" for user in train_users)
    poi_names = sorted({poi for index in train_idx for poi in samples[index].history_pois if poi})
    time_names = sorted({f"time:{int(pd.Timestamp.utcfromtimestamp(t).hour // 4)}" for index in train_idx for t in samples[index].history_times})
    node_names.extend(f"poi:{poi}" for poi in poi_names)
    node_names.extend(time_names)
    groups = _social_groups(data_dir, train_users)
    node_names.extend(f"group:{group_index}" for group_index in range(len(groups)))
    node2idx = {name: index for index, name in enumerate(node_names)}
    edges: List[Tuple[int, int, int]] = []
    user_to_group = {user: group_index for group_index, group in enumerate(groups) for user in group}
    for index in train_idx:
        sample = samples[index]
        user_name = f"user:{sample.user_id}"
        for poi, when in zip(sample.history_pois, sample.history_times):
            poi_name = f"poi:{poi}"
            time_name = f"time:{int(pd.Timestamp.utcfromtimestamp(when).hour // 4)}"
            if allow_user_nodes:
                _add_edge(edges, node2idx, user_name, 0, poi_name)
            _add_edge(edges, node2idx, poi_name, 3, time_name)
        for left, right in zip(sample.history_pois, sample.history_pois[1:]):
            _add_edge(edges, node2idx, f"poi:{left}", 1, f"poi:{right}")
        if allow_user_nodes and sample.user_id in user_to_group:
            _add_edge(edges, node2idx, user_name, 2, f"group:{user_to_group[sample.user_id]}")
    # Message passing is bidirectional, while each undirected edge is retained
    # once for the TransE auxiliary objective.
    unique_edges = list(dict.fromkeys(edges))
    message_edges = unique_edges + [(tail, relation, head) for head, relation, tail in unique_edges]
    if message_edges:
        edge_index = torch.tensor([[edge[0] for edge in message_edges], [edge[2] for edge in message_edges]], dtype=torch.long)
        edge_type = torch.tensor([edge[1] for edge in message_edges], dtype=torch.long)
        positives = torch.tensor(unique_edges, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_type = torch.empty((0,), dtype=torch.long)
        positives = torch.empty((0, 3), dtype=torch.long)
    event_nodes: List[np.ndarray] = []
    for sample in samples:
        names: List[str] = []
        if allow_user_nodes and f"user:{sample.user_id}" in node2idx:
            names.append(f"user:{sample.user_id}")
        for poi, when in zip(sample.history_pois, sample.history_times):
            names.extend([f"poi:{poi}", f"time:{int(pd.Timestamp.utcfromtimestamp(when).hour // 4)}"])
        if allow_user_nodes and sample.user_id in user_to_group:
            names.append(f"group:{user_to_group[sample.user_id]}")
        indices = [node2idx[name] for name in dict.fromkeys(names) if name in node2idx]
        if not indices:
            indices = [node2idx["dummy:0"]]
        event_nodes.append(np.asarray((indices + [-1] * max_event_nodes)[:max_event_nodes], dtype=np.int64))
    node_features = nn.Parameter(torch.randn(len(node2idx), hidden_dim) * 0.02)
    diagnostics = {
        "node_count": len(node2idx),
        "edge_count": len(unique_edges),
        "user_node_count": sum(name.startswith("user:") for name in node2idx),
        "poi_node_count": sum(name.startswith("poi:") for name in node2idx),
        "time_node_count": sum(name.startswith("time:") for name in node2idx),
        "group_node_count": sum(name.startswith("group:") for name in node2idx),
    }
    return GraphSpec(node2idx, edge_index, edge_type, positives, node_features, event_nodes, diagnostics)


def _negative_triples(positives: torch.Tensor, node_count: int, seed: int) -> torch.Tensor:
    if positives.numel() == 0:
        return positives.clone()
    generator = torch.Generator().manual_seed(seed)
    negatives = positives.clone()
    negatives[:, 2] = torch.randint(node_count, (len(negatives),), generator=generator)
    return negatives


class PaperDataset(Dataset):
    def __init__(self, samples: Sequence[PaperSample], indices: Sequence[int], event_nodes: Sequence[np.ndarray]):
        self.samples = samples
        self.indices = list(map(int, indices))
        self.event_nodes = event_nodes

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> Dict[str, object]:
        index = self.indices[position]
        sample = self.samples[index]
        return {
            "channels": {name: torch.tensor(sample.channels[name], dtype=torch.float32) for name in CHANNELS},
            "valid_mask": torch.tensor(sample.valid_mask, dtype=torch.bool),
            "scale_masks": {name: torch.tensor(sample.scale_masks[name], dtype=torch.bool) for name in SCALE_NAMES},
            "event_nodes": torch.tensor(self.event_nodes[index], dtype=torch.long),
            "label": torch.tensor(sample.label, dtype=torch.long),
            "index": torch.tensor(index, dtype=torch.long),
        }


def _collate(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    return {
        "channels": {name: torch.stack([item["channels"][name] for item in batch]) for name in CHANNELS},
        "valid_mask": torch.stack([item["valid_mask"] for item in batch]),
        "scale_masks": {name: torch.stack([item["scale_masks"][name] for item in batch]) for name in SCALE_NAMES},
        "event_nodes": torch.stack([item["event_nodes"] for item in batch]),
        "label": torch.stack([item["label"] for item in batch]),
        "index": torch.stack([item["index"] for item in batch]),
    }


def _move_batch(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    return {
        "channels": {name: value.to(device) for name, value in batch["channels"].items()},
        "valid_mask": batch["valid_mask"].to(device),
        "scale_masks": {name: value.to(device) for name, value in batch["scale_masks"].items()},
        "event_nodes": batch["event_nodes"].to(device),
        "label": batch["label"].to(device),
        "index": batch["index"].to(device),
    }


def _metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }


def _predict(model: KMTCA, loader: DataLoader, graph: GraphSpec, device: torch.device) -> Tuple[Dict[str, float], List[Dict[str, object]]]:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    rows: List[Dict[str, object]] = []
    with torch.no_grad():
        for raw_batch in loader:
            batch = _move_batch(raw_batch, device)
            output = model(batch["channels"], batch["valid_mask"], batch["scale_masks"], graph.node_features, graph.edge_index.to(device), graph.edge_type.to(device), batch["event_nodes"])
            probabilities = torch.softmax(output.logits, dim=-1).cpu().numpy()
            predictions = output.logits.argmax(dim=-1).cpu().numpy()
            labels = batch["label"].cpu().numpy()
            indices = batch["index"].cpu().numpy()
            y_true.extend(labels.tolist())
            y_pred.extend(predictions.tolist())
            for index, label, prediction, probability in zip(indices, labels, predictions, probabilities):
                rows.append({
                    "sample_index": int(index),
                    "true_label": int(label),
                    "pred_label": int(prediction),
                    "prob_negative": float(probability[0]),
                    "prob_neutral": float(probability[1]),
                    "prob_positive": float(probability[2]),
                })
    return _metrics(y_true, y_pred), rows


def _train_fold(
    samples: Sequence[PaperSample],
    layout: FeatureLayout,
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    test_idx: Sequence[int],
    data_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    participant_disjoint: bool,
    fold_seed: int,
) -> Tuple[Dict[str, float], List[Dict[str, object]], Dict[str, object], List[Dict[str, object]]]:
    fold_samples = apply_protocol_cues(samples, layout, train_idx, val_idx, test_idx, args.identity_mode, participant_disjoint, fold_seed)
    scaler = fit_scaler(fold_samples, train_idx)
    fold_samples = transform_samples(fold_samples, scaler)
    graph = build_graph(fold_samples, train_idx, data_dir, args.hidden_dim, args.identity_mode in {"full", "identity_only"})
    model = KMTCA(
        {name: fold_samples[0].channels[name].shape[-1] for name in CHANNELS},
        num_classes=3,
        hidden_dim=args.hidden_dim,
        heads=args.heads,
        num_relations=len(RELATION_NAMES),
        graph_layers=2,
        dropout=args.dropout,
    ).to(device)
    graph.node_features.data = graph.node_features.data.to(device)
    optimizer = torch.optim.Adam(list(model.parameters()) + [graph.node_features], lr=args.lr)
    criterion = FocalLoss(alpha=args.focal_alpha, gamma=args.focal_gamma)
    train_loader = DataLoader(PaperDataset(fold_samples, train_idx, graph.event_nodes), batch_size=args.batch_size, shuffle=True, collate_fn=_collate)
    val_loader = DataLoader(PaperDataset(fold_samples, val_idx, graph.event_nodes), batch_size=args.batch_size, shuffle=False, collate_fn=_collate)
    test_loader = DataLoader(PaperDataset(fold_samples, test_idx, graph.event_nodes), batch_size=args.batch_size, shuffle=False, collate_fn=_collate)
    edge_index = graph.edge_index.to(device)
    edge_type = graph.edge_type.to(device)
    positives = graph.positive_triples.to(device)
    negatives = _negative_triples(graph.positive_triples, len(graph.node2idx), fold_seed).to(device)
    best_state = copy.deepcopy(model.state_dict())
    best_node_features = graph.node_features.detach().clone()
    best_f1 = -1.0
    best_epoch = 0
    patience = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        graph.node_features.requires_grad_(True)
        for raw_batch in train_loader:
            batch = _move_batch(raw_batch, device)
            output = model(batch["channels"], batch["valid_mask"], batch["scale_masks"], graph.node_features, edge_index, edge_type, batch["event_nodes"])
            classification_loss = criterion(output.logits, batch["label"])
            if positives.numel():
                graph_loss = transe_margin_loss(output.node_embeddings, model.graph_encoder.relation_embeddings, positives, negatives, margin=args.kg_margin)
            else:
                graph_loss = output.logits.new_zeros(())
            loss = classification_loss + args.kg_loss_weight * graph_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [graph.node_features], max_norm=5.0)
            optimizer.step()
        val_metrics, _ = _predict(model, val_loader, graph, device)
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_node_features = graph.node_features.detach().clone()
            patience = 0
        else:
            patience += 1
            if patience >= args.patience:
                break
    model.load_state_dict(best_state)
    graph.node_features.data.copy_(best_node_features)
    test_metrics, predictions = _predict(model, test_loader, graph, device)
    manifest = {
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "kg_loss_weight": args.kg_loss_weight,
        "kg_margin": args.kg_margin,
        **graph.diagnostics,
    }
    audit = []
    for index in list(train_idx) + list(val_idx) + list(test_idx):
        sample = samples[index]
        max_history = max(sample.history_times) if sample.history_times else None
        audit.append({
            "sample_index": int(index),
            "event_id": _release_code(f"event:{sample.sample_id}"),
            "prompt_time_epoch": sample.prompt_time,
            "max_history_end_epoch": max_history,
            "strict_pre_prompt": bool(max_history is None or max_history < sample.prompt_time),
        })
    return test_metrics, predictions, manifest, audit


def _validation_split(trainval: np.ndarray, labels: np.ndarray, groups: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if len(set(groups[trainval])) >= 3:
        splitter = GroupShuffleSplit(n_splits=20, test_size=0.2, random_state=seed)
        best = None
        for relative_train, relative_val in splitter.split(trainval, labels[trainval], groups[trainval]):
            candidate_train, candidate_val = trainval[relative_train], trainval[relative_val]
            score = len(set(labels[candidate_train])) * 10 + len(set(labels[candidate_val]))
            if best is None or score > best[0]:
                best = (score, candidate_train, candidate_val)
        if best is not None:
            return best[1], best[2]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    relative_train, relative_val = next(splitter.split(trainval, labels[trainval]))
    return trainval[relative_train], trainval[relative_val]


def make_splits(samples: Sequence[PaperSample], protocol: str, seed: int) -> List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, bool]]:
    labels = np.asarray([sample.label for sample in samples], dtype=int)
    groups = np.asarray([sample.user_id for sample in samples])
    splits: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, bool]] = []
    if protocol == "known_user":
        for repeat in range(5):
            outer = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + repeat)
            trainval, test = next(outer.split(np.zeros(len(labels)), labels))
            inner = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + repeat + 100)
            relative_train, relative_val = next(inner.split(trainval, labels[trainval]))
            splits.append((repeat + 1, trainval[relative_train], trainval[relative_val], test, False))
        return splits
    if protocol == "participant_disjoint":
        n_splits = min(5, len(np.unique(groups)))
        if n_splits < 2:
            raise ValueError("Participant-disjoint evaluation needs at least two participants")
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (trainval, test) in enumerate(splitter.split(np.zeros(len(labels)), labels, groups), start=1):
            train, val = _validation_split(trainval, labels, groups, seed + fold)
            splits.append((fold, train, val, test, True))
        return splits
    if protocol == "loso":
        for fold, user in enumerate(sorted(np.unique(groups)), start=1):
            test = np.flatnonzero(groups == user)
            trainval = np.flatnonzero(groups != user)
            train, val = _validation_split(trainval, labels, groups, seed + fold)
            splits.append((fold, train, val, test, True))
        return splits
    raise ValueError(f"Unknown protocol {protocol}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paper-aligned K-MTCA CampTrajEmo evaluation")
    parser.add_argument("--data_root", required=True, help="Private directory containing the 15-participant CampTrajEmo workbooks")
    parser.add_argument("--output_dir", default="outputs/camptrajemo_paper_aligned")
    parser.add_argument("--protocol", choices=("known_user", "participant_disjoint", "loso", "all"), default="all")
    parser.add_argument("--identity_mode", choices=("full", "situation_only", "identity_only", "both_randomized"), default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--focal_alpha", type=float, default=0.25)
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--kg_loss_weight", type=float, default=0.1, help="TransE loss weight. The manuscript does not state the selected value, so this default is explicit.")
    parser.add_argument("--kg_margin", type=float, default=1.0)
    parser.add_argument("--max_stays", type=int, default=64)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main() -> None:
    args = parse_args()
    _seed_everything(args.seed)
    data_dir = Path(args.data_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    samples, layout = build_samples(data_dir, args.max_stays)
    participant_count = len({sample.user_id for sample in samples})
    if participant_count != PAPER_PARTICIPANTS:
        raise ValueError(
            f"CampTrajEmo paper runs require exactly {PAPER_PARTICIPANTS} participants, "
            f"found {participant_count}."
        )
    protocols = ["known_user", "participant_disjoint", "loso"] if args.protocol == "all" else [args.protocol]
    all_metrics: List[Dict[str, object]] = []
    all_predictions: List[Dict[str, object]] = []
    all_audits: List[Dict[str, object]] = []
    split_rows: List[Dict[str, object]] = []
    run_manifest = {
        "protocol_implementation": "paper_aligned",
        "participants": participant_count,
        "samples": len(samples),
        "channel_dimensions": {"spatiotemporal": layout.spatiotemporal_dim, "social_semantic": layout.place_dim, "interaction": layout.interaction_dim},
        "windows_hours": {"short": 8, "medium": 24, "long": 168},
        "data_root": "private_input_not_recorded",
        "device": str(device),
        "identity_mode": args.identity_mode,
        "args": vars(args),
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    for protocol in protocols:
        protocol_dir = output_dir / protocol
        protocol_dir.mkdir(parents=True, exist_ok=True)
        for fold_id, train_idx, val_idx, test_idx, participant_disjoint in make_splits(samples, protocol, args.seed):
            metrics, predictions, manifest, audit = _train_fold(
                samples, layout, train_idx, val_idx, test_idx, data_dir, args, device, participant_disjoint, args.seed + fold_id
            )
            metrics_row = {"protocol": protocol, "fold_id": fold_id, **metrics, **manifest}
            all_metrics.append(metrics_row)
            for row in predictions:
                sample = samples[row.pop("sample_index")]
                row.update({"protocol": protocol, "fold_id": fold_id, "event_id": _release_code(f"event:{sample.sample_id}"), "participant_id": _release_code(f"participant:{sample.user_id}")})
                all_predictions.append(row)
            for row in audit:
                row.update({"protocol": protocol, "fold_id": fold_id})
                all_audits.append(row)
            for split_name, indices in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
                for index in indices:
                    sample = samples[int(index)]
                    split_rows.append({"protocol": protocol, "fold_id": fold_id, "split": split_name, "event_id": _release_code(f"event:{sample.sample_id}"), "participant_id": _release_code(f"participant:{sample.user_id}"), "label": sample.label})
    metrics_frame = pd.DataFrame(all_metrics)
    predictions_frame = pd.DataFrame(all_predictions)
    pd.DataFrame(split_rows).to_csv(output_dir / "split_indices.csv", index=False)
    predictions_frame.to_csv(output_dir / "predictions.csv", index=False)
    pd.DataFrame(all_audits).to_csv(output_dir / "temporal_audit.csv", index=False)
    metrics_frame.to_csv(output_dir / "fold_metrics.csv", index=False)
    summary = metrics_frame.groupby("protocol", as_index=False).agg({"accuracy": ["mean", "std"], "macro_precision": ["mean", "std"], "macro_recall": ["mean", "std"], "macro_f1": ["mean", "std"]})
    summary.columns = ["_".join(column).strip("_") for column in summary.columns.to_flat_index()]
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

