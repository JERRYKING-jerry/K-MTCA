"""Participant-identity probe for the paper's Situation-only inputs.

This diagnostic intentionally uses no emotion labels.  It measures how much
participant information remains in the permitted spatiotemporal, POI-category,
and aggregate interaction features after explicit identity cues are removed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment.camptrajemo_paper_aligned import PAPER_PARTICIPANTS, apply_protocol_cues, build_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe residual participant identity in Situation-only inputs")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--output_dir", default="outputs/camptrajemo_identity_probe")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_stays", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples, layout = build_samples(Path(args.data_root).expanduser().resolve(), args.max_stays)
    participant_count = len({sample.user_id for sample in samples})
    if participant_count != PAPER_PARTICIPANTS:
        raise ValueError(
            f"CampTrajEmo paper runs require exactly {PAPER_PARTICIPANTS} participants, "
            f"found {participant_count}."
        )
    all_indices = np.arange(len(samples), dtype=int)
    situation = apply_protocol_cues(
        samples,
        layout,
        all_indices,
        all_indices,
        all_indices,
        "situation_only",
        False,
        args.seed,
    )
    features = []
    user_names = []
    for sample in situation:
        parts = []
        for channel in ("spatiotemporal", "social_semantic", "interaction"):
            values = sample.channels[channel][sample.valid_mask]
            parts.append(values.mean(axis=0) if len(values) else np.zeros(sample.channels[channel].shape[-1], dtype=np.float32))
        features.append(np.concatenate(parts))
        user_names.append(sample.user_id)
    x = np.asarray(features, dtype=np.float32)
    users = sorted(set(user_names))
    user_to_label = {user: index for index, user in enumerate(users)}
    y = np.asarray([user_to_label[user] for user in user_names], dtype=int)
    groups = np.asarray(user_names)
    n_splits = min(5, len(users))
    if n_splits < 2:
        raise ValueError("Identity probe needs at least two participants")
    splitter = GroupKFold(n_splits=n_splits)
    rows = []
    for fold, (train, test) in enumerate(splitter.split(x, y, groups), start=1):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=args.seed + fold))
        model.fit(x[train], y[train])
        prediction = model.predict(x[test])
        rows.append({
            "fold_id": fold,
            "macro_f1": float(f1_score(y[test], prediction, labels=np.arange(len(users)), average="macro", zero_division=0)),
            "train_samples": len(train),
            "test_samples": len(test),
        })
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "identity_probe_metrics.csv", index=False)
    summary = {
        "participants": len(users),
        "chance_macro_f1": 1.0 / len(users),
        "mean_macro_f1": float(frame["macro_f1"].mean()),
        "std_macro_f1": float(frame["macro_f1"].std(ddof=1)) if len(frame) > 1 else 0.0,
        "input_protocol": "Situation-only",
        "emotion_labels_used": False,
    }
    (output_dir / "summary.json").write_text(pd.Series(summary).to_json(indent=2), encoding="utf-8")
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()

