"""Collect the exp06 test metrics into two CSV files.

Reads runs/exp06/<backbone>_<dataset>_seed<s>/metrics/metrics.json and writes:
  - runs/exp06/summary_runs.csv: one row per finished run,
  - runs/exp06/summary.csv: mean and sample standard deviation over the seeds per
    (backbone, dataset), with the number of seeds found.

Balanced accuracy is the macro-averaged recall (recall_macro in metrics.json).

    python -m scripts.summarize_exp06
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NAME = re.compile(r"^(?P<backbone>[a-z0-9]+)_(?P<dataset>released|psoriasis_c)_seed(?P<seed>\d+)$")
METRICS = {"accuracy": "accuracy", "f1_macro": "macro_f1", "recall_macro": "balanced_accuracy"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs" / "exp06"), help="exp06 runs folder")
    args = ap.parse_args()
    runs = Path(args.runs)

    rows = []
    for path in sorted(runs.glob("*/metrics/metrics.json")):
        m = NAME.match(path.parent.parent.name)
        if not m:
            continue
        metrics = json.loads(path.read_text())
        rows.append({"backbone": m["backbone"], "dataset": m["dataset"], "seed": int(m["seed"]),
                     **{out: metrics[key] for key, out in METRICS.items()}})
    if not rows:
        raise SystemExit(f"No finished runs found in {runs}")

    per_run = pd.DataFrame(rows).sort_values(["backbone", "dataset", "seed"])
    per_run.to_csv(runs / "summary_runs.csv", index=False)

    g = per_run.groupby(["backbone", "dataset"])
    summary = g[list(METRICS.values())].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "seeds", g.size())
    summary = summary.reset_index()
    summary.to_csv(runs / "summary.csv", index=False)

    with pd.option_context("display.width", 160, "display.float_format", "{:.4f}".format):
        print(summary.to_string(index=False))
    print(f"\nWrote {runs / 'summary_runs.csv'} and {runs / 'summary.csv'}")


if __name__ == "__main__":
    main()
