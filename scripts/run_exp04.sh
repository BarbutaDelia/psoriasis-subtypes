#!/usr/bin/env bash
# Exp 04: train the exp01 pipeline on Psoriasis-C with three seeds, then evaluate each
# model on the Psoriasis-C test split and on the doctor set (Psoriasis/test2).
#
# Run from the project root, with the Python environment already active:
#     bash scripts/run_exp04.sh
#
# Safe to rerun: a seed whose model already exists is not retrained, and a finished
# doctor evaluation is not repeated. Logs go to runs/logs/.
set -euo pipefail

mkdir -p runs/logs
for seed in 42 43 44; do
  cfg="configs/exp04_psoriasis_c_seed${seed}.yaml"
  doc="configs/exp04_psoriasis_c_seed${seed}_doctor.yaml"
  run="runs/exp04_psoriasis_c_seed${seed}"
  log="runs/logs/exp04_seed${seed}.log"
  echo "=== seed ${seed} (log: ${log})"
  {
    if [ -f "${run}/models/inceptionv3_best.keras" ]; then
      echo "Model for seed ${seed} already trained, skipping training."
    else
      # Training also evaluates on the Psoriasis-C test split and saves the metrics.
      python -m scripts.run_train --config "$cfg"
    fi
    # Figures for the Psoriasis-C test split. --force only rewrites the metrics that
    # training just saved for this same model.
    if [ ! -d "${run}/figures" ] || [ -z "$(ls -A "${run}/figures" 2>/dev/null)" ]; then
      python -m scripts.run_visualize --config "$cfg" --force
    fi
    # Doctor set, written to its own folder. Skipped where the doctor photos are not
    # present (e.g. a shared server); run it later on the machine that has them.
    if [ ! -d "Psoriasis/test2" ]; then
      echo "Psoriasis/test2 not found, skipping the doctor evaluation for seed ${seed}."
    elif [ -f "${run}_doctor/metrics/metrics.json" ]; then
      echo "Doctor evaluation for seed ${seed} already done, skipping."
    else
      python -m scripts.run_visualize --config "$doc"
    fi
  } 2>&1 | tee -a "$log"
done
echo "Done. Metrics are in runs/exp04_psoriasis_c_seed*/metrics/metrics.json (Psoriasis-C test)"
echo "and runs/exp04_psoriasis_c_seed*_doctor/metrics/metrics.json (doctor set)."
