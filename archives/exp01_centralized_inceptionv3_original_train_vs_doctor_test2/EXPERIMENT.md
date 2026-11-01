# Exp 01 — Centralized InceptionV3: original test vs doctor test2

**Archive folder:** `archives/exp01_centralized_inceptionv3_original_train_vs_doctor_test2/`  
**Archived on:** 2026-11-01  
**Project:** `fl-psoriasis-subtypes`  
**Git commit at archive time:** `9da2e6dcdf93c5bd45870842360e834332b22fc2` (local `main`; later commits may add overwrite guards)

This archive freezes the **first centralized experiment**: train on the original psoriasis dataset, evaluate on the matched hold-out `test/`, then evaluate the **same checkpoint** on an external clinical set `test2/` (doctor photos).

**Do not write into this folder.** Training/eval scripts refuse paths under `archives/`. Use a new `paths.results_dir` for new work.

---

## What this experiment did

### Goal

1. Train a single InceptionV3 classifier (6 psoriasis subtypes) on the original local dataset.
2. Measure in-domain test performance (`Psoriasis/test`).
3. Measure out-of-domain performance on a second image set (`Psoriasis/test2`) without retraining — same weights, different test distribution.

### Model

- Backbone: **InceptionV3** (ImageNet, `include_top=False`)
- Input size: **299×299**, batch **32**, seed **42**
- Head: GAP → BatchNorm → Dropout(0.3) → Dense(1024)+LeakyReLU → Dense(512)+LeakyReLU → Softmax(6)
- Phase 1: frozen backbone, RMSprop `lr=1e-3`, up to **25** epochs  
- Phase 2: fine-tune last 20% of backbone (BatchNorm kept frozen), RMSprop `lr=1e-4`, up to **10** epochs  
- Callbacks: EarlyStopping(`val_accuracy`, patience=5, restore_best_weights), ReduceLROnPlateau(`val_loss`, factor=0.2, patience=3), ModelCheckpoint(best `val_accuracy`)
- Class order (saved with the model):

```text
["erythrodermic", "guttate", "inverse", "nail", "plaque", "pustular"]
```

### Dataset layout used

```text
Psoriasis/
├── train/<6 class folders>/
├── val/<6 class folders>/
├── test/<6 class folders>/     # in-domain evaluation
└── test2/<6 class folders>/    # doctor / external evaluation
```

| Folder | Label key |
|--------|-----------|
| Erythrodermic Psoriasis | erythrodermic |
| Guttate Psoriasis | guttate |
| Inverse Psoriasis | inverse |
| Nail Psoriasis | nail |
| Plaque Psoriasis | plaque |
| Pustular Psoriasis | pustular |

### Image counts (at archive time)

| Split | Images |
|-------|--------|
| train | 2406 |
| val | 512 |
| test | 522 |
| test2 | 521 |

**test2 notes**

- Files were originally `.JPG`; loader matched lowercase `.jpg` until renamed.
- Nested `Pustular Psoriasis/Scalp Psoriasis/` had to be flattened into pustular.
- After cleanup, test2 is plaque-heavy (~266 plaque vs ~28 inverse).

### Pipeline steps that were run

**A. Training + in-domain test** → archived as `01_centralized_train_eval_on_original_test/`

```bash
python -m scripts.run_train --config archives/exp01_centralized_inceptionv3_original_train_vs_doctor_test2/configs/config.train_original.yaml
python -m scripts.run_visualize --config archives/exp01_centralized_inceptionv3_original_train_vs_doctor_test2/configs/config.train_original.yaml
```

(Historical live paths: `test_dir=Psoriasis/test`, `results_dir=./results`.)

**B. External doctor evaluation** → archived as `02_same_model_eval_on_doctor_test2/`

```bash
mkdir -p results_centralized_eval_doctor/models
cp results/models/inceptionv3_best.keras results_centralized_eval_doctor/models/
cp results/models/inceptionv3_classes.json results_centralized_eval_doctor/models/
python -m scripts.run_visualize --config archives/exp01_centralized_inceptionv3_original_train_vs_doctor_test2/configs/config.eval_doctor_test2.yaml
```

No retraining on test2.

---

## Headline results

### In-domain (`Psoriasis/test`) — `01_centralized_train_eval_on_original_test/`

| Metric | Value |
|--------|-------|
| Accuracy | **0.9847** |
| Precision (macro) | 0.9847 |
| Recall (macro) | 0.9851 |
| F1 (macro) | 0.9848 |

### External doctor set (`Psoriasis/test2`) — `02_same_model_eval_on_doctor_test2/`

| Metric | Value |
|--------|-------|
| Accuracy | **0.4530** |
| Precision (macro) | 0.5805 |
| Recall (macro) | 0.5763 |
| F1 (macro) | 0.4300 |

Domain shift: original data ~480px curated crops; test2 ~4k phone/clinical photos, plaque-dominated.

---

## Archive contents

```text
archives/exp01_centralized_inceptionv3_original_train_vs_doctor_test2/
├── EXPERIMENT.md
├── configs/
│   ├── config.train_original.yaml
│   └── config.eval_doctor_test2.yaml
├── 01_centralized_train_eval_on_original_test/   # copy of ./results
└── 02_same_model_eval_on_doctor_test2/           # copy of ./results_centralized_eval_doctor
```

### Model SHA-256 (same checkpoint in both trees)

| File | SHA-256 |
|------|---------|
| `inceptionv3_best.keras` | `bbcb77814ec1fa61a08265d7a962fc5c27dd747e19b827509d30867aea855c6c` |
| `inceptionv3_classes.json` | `0eb215e4434441c6a45b290687fa910c11284120de4e4eb87ce788a282d3eb22` |

```bash
shasum -a 256 archives/exp01_centralized_inceptionv3_original_train_vs_doctor_test2/01_centralized_train_eval_on_original_test/models/inceptionv3_best.keras
```

---

## How to redo from scratch

### Environment

Python **3.10–3.12** (not 3.14 — no TensorFlow wheels):

```bash
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Reproduce (writes to live `results*` paths from the archived configs)

If those folders already exist, either delete/rename them or pass `--force`:

```bash
python -m scripts.run_train --config archives/exp01_centralized_inceptionv3_original_train_vs_doctor_test2/configs/config.train_original.yaml --force
python -m scripts.run_visualize --config archives/exp01_centralized_inceptionv3_original_train_vs_doctor_test2/configs/config.train_original.yaml --force

mkdir -p results_centralized_eval_doctor/models
cp results/models/inceptionv3_best.keras results_centralized_eval_doctor/models/
cp results/models/inceptionv3_classes.json results_centralized_eval_doctor/models/
python -m scripts.run_visualize --config archives/exp01_centralized_inceptionv3_original_train_vs_doctor_test2/configs/config.eval_doctor_test2.yaml --force
```

Prefer copying the archived checkpoint into a **fresh** results dir instead of using `--force` on old experiment folders.

### Caveats

- Metrics won’t be bit-identical across GPU runs; the domain gap should.
- Extension matching is case-sensitive unless code is updated.
- Never point `results_dir` at this archive folder.

---

## Syncing to another machine

Copy this archive (or models + `EXPERIMENT.md` + `configs/`) and the `Psoriasis/` tree; checkout matching code. New experiments → new `results_dir` names.
