# InceptionV3 Psoriasis Classifier

A project for classifying psoriasis clinical images into six subtypes
using a transfer-learning model based on **InceptionV3**.

The pipeline loads image data from disk, trains a classifier in two phases (frozen
backbone head, then partial fine-tuning), evaluates on a held-out test set, and
writes models, metrics, predictions, and figures under `paths.results_dir` in
`config.yaml`. Use a **new** `results_dir` per experiment so prior runs are not
overwritten (scripts refuse to clobber existing outputs unless you pass `--force`).
Frozen experiments live under `archives/`.

**Classes:** erythrodermic, guttate, inverse, nail, plaque, pustular.

## Dataset layout

Point `config.yaml` at a directory with `train/`, `val/`, and `test/` splits. Each
split contains one folder per subtype; images may be `.jpg`, `.jpeg`, `.png`, or
`.webp`.

```
Psoriasis/
├── train/<class folder>/*.{jpg,jpeg,png,webp}
├── val/<class folder>/*.{jpg,jpeg,png,webp}
└── test/<class folder>/*.{jpg,jpeg,png,webp}
```

| Folder name               | Label key     |
|---------------------------|---------------|
| Erythrodermic Psoriasis   | erythrodermic |
| Guttate Psoriasis         | guttate       |
| Inverse Psoriasis         | inverse       |
| Nail Psoriasis            | nail          |
| Plaque Psoriasis          | plaque        |
| Pustular Psoriasis        | pustular      |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Edit `config.yaml` to set `paths.dataset_dir` to your dataset root (default:
`./Psoriasis`).

## Run

From the project root (set a unique `paths.results_dir` in `config.yaml` first):

```bash
# Train (two-phase: frozen head, then partial fine-tune)
python3 -m scripts.run_train --config config.yaml

# Evaluate on test set and save figures + predictions
python3 -m scripts.run_visualize --config config.yaml
```

Add `--show` to `run_visualize` to display figures interactively.  
Add `--force` only if you intentionally want to overwrite an existing `results_dir`.

### Backbone

`training.backbone` in the config selects the pretrained network: `inceptionv3`
(default, used when the key is missing), `resnet50` or `inceptionresnetv2`. The heads
follow Lakshmi et al. (Sci Rep 16:7007, 2026). Set `training.img_size` to match
(299 for InceptionV3, 224 for the other two). Model files are named after the backbone,
e.g. `<results_dir>/models/resnet50_best.keras`.

### Exp 06: three architectures, with and without leakage

Configs in `configs/exp06/`, one per backbone × dataset × seed
(`<backbone>_<dataset>_seed<s>.yaml`, dataset `released` or `psoriasis_c`, seeds 42–44).
Each run writes to its own folder `runs/exp06/<backbone>_<dataset>_seed<s>/`.

```bash
python -m scripts.make_exp06_configs        # (re)create the 18 configs, refuses to change existing ones
bash scripts/run_exp06.sh                   # train + evaluate everything, skips finished runs
BACKBONES="resnet50" SEEDS="42" bash scripts/run_exp06.sh   # a subset
DRY_RUN=1 bash scripts/run_exp06.sh         # list what is trained and what is left
python -m scripts.summarize_exp06           # runs/exp06/summary.csv (mean ± sd over seeds)
```

## Results

Artifacts are written under whatever you set as `paths.results_dir` (example layout):

| Path | Description |
|------|-------------|
| `<results_dir>/models/<backbone>_best.keras` | Best checkpoint |
| `<results_dir>/models/<backbone>_classes.json` | Class order used during training |
| `<results_dir>/metrics/training_history.json` | Per-epoch history (both phases) |
| `<results_dir>/metrics/classification_report.txt` | Classification report |
| `<results_dir>/metrics/metrics.json` | Accuracy, macro precision/recall/F1 |
| `<results_dir>/metrics/confusion_matrix.csv` | Raw confusion matrix counts |
| `<results_dir>/predictions/test_predictions.csv` | Per-image predictions |
| `<results_dir>/figures/confusion_matrix.png` | Confusion matrix + metrics table |
| `<results_dir>/figures/samples_<class>.png` | Sample test images per predicted class |

See `archives/` for frozen past experiments (e.g. original vs doctor test2).

## Hardware and reproducibility

Training at 299×299 is slow on CPU; a CUDA-enabled GPU is recommended.

Seeds are fixed (`seed=42`) for Python, NumPy, and TensorFlow. Exact bit-for-bit
reproducibility is not guaranteed with GPU/cuDNN and data augmentation; results
should be close across runs, not identical.

## Project structure

```
├── config.yaml
├── requirements.txt
├── src/
│   ├── classes.py      # class list, label mapping, display names
│   ├── config.py       # load config.yaml
│   ├── data.py         # dataframe + generators
│   ├── model.py        # backbones (InceptionV3, ResNet50, InceptionResNetV2) build/compile
│   ├── train.py        # two-phase training
│   ├── evaluate.py     # metrics + predictions
│   ├── visualize.py    # figures
│   └── io_utils.py     # seeding + save helpers
└── scripts/
    ├── run_train.py
    └── run_visualize.py
```


TODO: there is data leakage when the split was done, due to the fact that there were images from the same patient. This should be addressed later!!

Also there are 6 images that are included in 2 folders (IMG_1003 is both guttate and plaque)