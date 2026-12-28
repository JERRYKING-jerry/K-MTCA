# K-MTCA

Paper-aligned research code for **Situated Context Decoding with Knowledge Graph Reasoning for Emotion Recognition from Human Mobility Trajectories**.

This public repository contains implementation code, model components, private-data adapters, protocol configuration, and unit tests. It is intentionally code-only.

## Public-release policy

- The CampTrajEmo implementation is defined for the paper's 15-participant study design.
- This branch contains implementation code only.
- Raw data, derived data, participant records, predictions, split assignments, metrics, checkpoints, figures, tables, and other empirical results are withheld.
- 相关真实数据和实验结果待论文发表后公开。
- Public Git history is reset to this code-only release. Private working history and update records are not included in the public branch.

## Repository map

| Path | Contents |
|---|---|
| `kmtca/` | Paper-aligned tri-channel co-attention, multi-scale aggregation, relation-aware graph encoder, focal loss, and TransE-style regularization |
| `experiment/camptrajemo_paper_aligned.py` | 15-participant CampTrajEmo training and evaluation entry point. It reads only a private data directory |
| `experiment/camptrajemo_strict_generalization.py` | Compatibility entry point for the paper-aligned runner |
| `experiment/camptrajemo_identity_probe.py` | Private identity-cue diagnostic entry point |
| `model/` | Supporting trajectory, POI, social, graph, and training modules |
| `configs/paper/` | Paper protocol and model configuration |
| `docs/` | Public implementation and privacy notes |
| `tests/test_paper_model.py` | Code-level model tests |

## Install and test

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Private CampTrajEmo execution

Place the authorized, private preprocessed workbooks outside this repository and pass their directory with `--data_root`.

```bash
python experiment/camptrajemo_strict_generalization.py \
  --data_root /private/camptrajemo \
  --output_dir /private/camptrajemo_outputs \
  --protocol all \
  --identity_mode full
```

The runner implements the three manuscript channels, nested 8-hour/24-hour/7-day temporal masks, fold-local typed graph construction, focal classification loss, and TransE-style knowledge-graph regularization. It writes outputs only to the caller-specified private directory. No output directory belongs in a public commit.

See [paper alignment](docs/PAPER_ALIGNMENT.md), [implementation details](docs/PAPER_IMPLEMENTATION.md), and [data and privacy](docs/DATA_AND_PRIVACY.md).
