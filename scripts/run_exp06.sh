#!/usr/bin/env bash
# Exp 06: the three architectures of Lakshmi et al. (ResNet50, InceptionResNetV2,
# InceptionV3), each trained on the released splits (with leakage) and on Psoriasis-C
# (without), with three seeds. Configs: configs/exp06/. Results: runs/exp06/<run>/.
#
# Run from the project root, with the Python environment already active:
#     bash scripts/run_exp06.sh
#
# Select a subset with space-separated filters (defaults: everything):
#     BACKBONES="resnet50" DATASETS="psoriasis_c" SEEDS="42 43" bash scripts/run_exp06.sh
# DRY_RUN=1 only lists what would run.
#
# Safe to rerun: a run whose model already exists is not retrained, and its figures
# are made only if missing. Logs go to runs/logs/exp06_<run>.log.
set -euo pipefail

BACKBONES="${BACKBONES:-resnet50 inceptionresnetv2 inceptionv3}"
DATASETS="${DATASETS:-released psoriasis_c}"
SEEDS="${SEEDS:-42 43 44}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p runs/logs
for backbone in $BACKBONES; do
  for dataset in $DATASETS; do
    for seed in $SEEDS; do
      name="${backbone}_${dataset}_seed${seed}"
      cfg="configs/exp06/${name}.yaml"
      run="runs/exp06/${name}"
      log="runs/logs/exp06_${name}.log"
      if [ ! -f "$cfg" ]; then
        echo "Missing config ${cfg}. Run: python -m scripts.make_exp06_configs" >&2
        exit 1
      fi
      if [ "$DRY_RUN" = "1" ]; then
        if [ -f "${run}/models/${backbone}_best.keras" ]; then state="trained"; else state="to train"; fi
        echo "${name}: ${state}"
        continue
      fi
      echo "=== ${name} (log: ${log})"
      {
        if [ -f "${run}/models/${backbone}_best.keras" ]; then
          echo "Model for ${name} already trained, skipping training."
        else
          # Training also evaluates on the test split and saves the metrics.
          python -m scripts.run_train --config "$cfg"
        fi
        # Figures. --force only rewrites the metrics that training saved for this model.
        if [ ! -d "${run}/figures" ] || [ -z "$(ls -A "${run}/figures" 2>/dev/null)" ]; then
          python -m scripts.run_visualize --config "$cfg" --force
        fi
      } 2>&1 | tee -a "$log"
    done
  done
done
if [ "$DRY_RUN" != "1" ]; then
  echo "Done. Summarize with: python -m scripts.summarize_exp06"
fi
