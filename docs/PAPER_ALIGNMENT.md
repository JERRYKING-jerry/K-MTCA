# Paper-to-code alignment

This document records the implementation that is intentionally public. It does not publish empirical evidence.

| Paper component | Public implementation |
|---|---|
| Three Situated Behavior Profile channels | `kmtca/model.py` and `experiment/camptrajemo_paper_aligned.py` |
| Tri-channel self and cross attention | `kmtca.TriChannelCoAttention` |
| Nested 8-hour, 24-hour, and 7-day aggregation | `kmtca.MultiScaleTemporalAggregation` and `configs/paper/camptrajemo.json` |
| Typed heterogeneous graph reasoning | `kmtca.RelationAwareGraphEncoder` |
| Focal classification loss | `kmtca.FocalLoss` |
| TransE-style knowledge-graph regularization | `kmtca.transe_margin_loss` and the paper-aligned training loop |
| CampTrajEmo private-data adapter | `experiment/camptrajemo_paper_aligned.py` |
| Identity-cue controls | `experiment/camptrajemo_identity_probe.py` |
| Compatibility entry point | `experiment/camptrajemo_strict_generalization.py` |

The implementation is configured only for the paper's 15-participant CampTrajEmo study design.

All raw data, derived data, predictions, split assignments, fold metrics, checkpoints, figures, tables, and other empirical results are withheld. 相关内容待论文发表后公开。 Public update records are not retained in this branch.
