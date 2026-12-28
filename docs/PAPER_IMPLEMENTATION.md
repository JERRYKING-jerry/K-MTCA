# Paper-aligned implementation

`experiment/camptrajemo_paper_aligned.py` is the public CampTrajEmo runner for the paper's 15-participant study design. `experiment/camptrajemo_strict_generalization.py` is a compatibility entry point that dispatches to it.

## Private data contract

The runner reads files from a private `--data_root` directory.

- `stay_points.xlsx` is required. It must contain participant, start time, end time, and three-class emotion columns. Optional mobility fields include `poi_id`, `lat`, `lon`, `dura`, `r`, `n_points`, and `poi_distance_m`.
- `social_pattern.xlsx` is optional. It supplies pre-prompt interaction context when available.
- `social_graph.xlsx` and `social_graph_edges.xlsx` are optional graph sources.
- A POI workbook with `poi_id` and `category` columns is optional. Otherwise `poi_category` from `stay_points.xlsx` is used when available.

No workbook, identifier, sample, or derived result is included in the public repository.

## Private execution

```bash
python experiment/camptrajemo_strict_generalization.py \
  --data_root /private/camptrajemo \
  --output_dir /private/camptrajemo_outputs \
  --protocol all \
  --identity_mode full
```

The runner accepts `situation_only`, `identity_only`, and `both_randomized` cue controls. Outputs stay in the caller-specified private directory and must not be committed.

The manuscript specifies focal-loss parameters and a lambda sensitivity sweep. The selected main-run lambda is not stated in the supplied description, so the code exposes `--kg_loss_weight` and uses `0.1` as an explicit default. Set it only from the private, authorized study configuration.

所有真实数据和结果待论文发表后公开。
