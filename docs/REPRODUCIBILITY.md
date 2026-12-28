# Private reproducibility guide

This guide describes how an authorized researcher can run the paper-aligned code without publishing study materials.

1. Install the requirements in a private environment.
2. Place the authorized CampTrajEmo preprocessed workbooks in a private directory.
3. Run `experiment/camptrajemo_paper_aligned.py` or its compatibility entry point with `--data_root` and a private `--output_dir`.
4. Keep all inputs, outputs, logs, checkpoints, predictions, metrics, and split files outside this repository.
5. Record any private seeds and environment details in the study's internal record.

The public release contains only code, configuration, documentation, and code-level tests. It contains no raw or derived data and no empirical result.

真实数据和结果待论文发表后公开。公开分支不保留更新记录。
