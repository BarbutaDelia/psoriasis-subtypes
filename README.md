# InceptionV3 Psoriasis Classifier

A project for classifying psoriasis clinical images into six subtypes
using a transfer-learning model based on **InceptionV3**.

The pipeline loads image data from disk, trains a classifier in two phases (frozen
backbone head, then partial fine-tuning), evaluates on a held-out test set, and
writes models, metrics, predictions, and figures to `results/`.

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
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Edit `config.yaml` to set `paths.dataset_dir` to your dataset root (default:
`./Psoriasis`).

## Run

From the project root:

```bash
# Train (two-phase: frozen head, then partial fine-tune)
python -m scripts.run_train --config config.yaml

# Evaluate on test set and save figures + predictions
python -m scripts.run_visualize --config config.yaml
```

Add `--show` to `run_visualize` to display figures interactively in addition to
saving them.

## Results

Artifacts are written under `results/`:

| Path | Description |
|------|-------------|
| `results/models/inceptionv3_best.keras` | Best checkpoint |
| `results/models/inceptionv3_classes.json` | Class order used during training |
| `results/metrics/training_history.json` | Per-epoch history (both phases) |
| `results/metrics/classification_report.txt` | Classification report |
| `results/metrics/metrics.json` | Accuracy, macro precision/recall/F1 |
| `results/metrics/confusion_matrix.csv` | Raw confusion matrix counts |
| `results/predictions/test_predictions.csv` | Per-image predictions |
| `results/figures/confusion_matrix.png` | Confusion matrix + metrics table |
| `results/figures/samples_<class>.png` | Sample test images per predicted class |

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
│   ├── model.py        # InceptionV3 build/compile
│   ├── train.py        # two-phase training
│   ├── evaluate.py     # metrics + predictions
│   ├── visualize.py    # figures
│   └── io_utils.py     # seeding + save helpers
└── scripts/
    ├── run_train.py
    └── run_visualize.py
```
