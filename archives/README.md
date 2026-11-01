# Experiment archives

Frozen runs. The training/eval scripts **refuse to write into `archives/`**.

| Archive folder | What it is |
|----------------|------------|
| [`exp01_centralized_inceptionv3_original_train_vs_doctor_test2/`](exp01_centralized_inceptionv3_original_train_vs_doctor_test2/EXPERIMENT.md) | Exp 01 — centralized InceptionV3 trained on original `train/val`, evaluated on original `test` (~98%), then the **same** checkpoint evaluated on doctor `test2` (~45%) |

Inside each archive:

- `EXPERIMENT.md` — how to reproduce
- `configs/` — exact YAML used
- numbered result trees (models/metrics/figures; bulky files are gitignored)

**Convention:** one archive folder per experiment; use a clear `expNN_...` name. New work goes to a **new** `paths.results_dir`, never into an archive or an old results folder (unless you pass `--force`).
