#!/usr/bin/env bash
# Exp 04: train the exp01 pipeline on Psoriasis-C with three seeds, then evaluate each
# model on the Psoriasis-C test split and on the doctor set (Psoriasis/test2).
#
# Run from the project root, with the Python environment already active:
#     bash scripts/run_exp04.sh
#
# Each step refuses to overwrite an existing run (no --force is passed), so a finished
# seed is never overwritten. Logs go to runs/logs/.
set -euo pipefail

mkdir -p runs/logs
for seed in 42 43 44; do
  cfg="configs/exp04_psoriasis_c_seed${seed}.yaml"
  doc="configs/exp04_psoriasis_c_seed${seed}_doctor.yaml"
  log="runs/logs/exp04_seed${seed}.log"
  echo "=== seed ${seed} (log: ${log})"
  {
    python -m scripts.run_train --config "$cfg"
    python -m scripts.run_visualize --config "$cfg"
    python -m scripts.run_visualize --config "$doc"
  } 2>&1 | tee "$log"
done
echo "Done. Metrics are in runs/exp04_psoriasis_c_seed*/metrics/metrics.json (Psoriasis-C test)"
echo "and runs/exp04_psoriasis_c_seed*_doctor/metrics/metrics.json (doctor set)."
