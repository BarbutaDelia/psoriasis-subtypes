"""Audit of the released psoriasis dataset (Section 2 of the paper).

Recomputes, from the image files alone, every number reported about the released
dataset: file counts, exact copies (MD5), transformed copies (dHash over the 8
rotations/flips, with the threshold calibrated as in ``build_psoriasis_c``),
leakage between splits, label conflicts and image resolution per class. It also
counts the external clinical set used in Section 1.

Writes ``<out>/audit.json`` and prints a readable summary.

    python -m scripts.audit_released_dataset
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.build_psoriasis_c import (  # noqa: E402
    DSU, SPLITS, build_items, calibrate, features, positive_specs, scan, similarity,
)

# Class sizes reported by Lakshmi et al. (Sci. Rep. 16:7007, 2026), Dataset section.
REPORTED = {"erythrodermic": 613, "guttate": 556, "inverse": 604, "nail": 553,
            "plaque": 524, "psoriatic_arthritis": 569, "pustular": 590}
REPORTED_TOTAL = 4005
REPORTED_SPLITS = {"train": 2800, "val": 597, "test": 608}
THUMB_MAX_PIXELS = 294 * 222  # "small images" in Section 2


def pct(a: int, b: int) -> float:
    return round(100 * a / b, 1)


def file_checks(files: pd.DataFrame) -> dict:
    modes, formats, with_exif = Counter(), Counter(), 0
    for p in files["path"]:
        with Image.open(p) as im:
            modes[im.mode] += 1
            formats[im.format] += 1
            with_exif += int(len(im.getexif()) > 0)
    return {"formats": dict(formats), "modes": dict(modes), "files_with_exif": with_exif}


def dhash_groups(items: pd.DataFrame, doctor: pd.DataFrame, work: Path) -> tuple[np.ndarray, dict]:
    """Group distinct files that are the same photograph up to rotation/flip/resize."""
    pos = positive_specs(items)
    f = {s: features("dhash", s, items, doctor, pos, work) for s in ("paper", "doctor", "pos")}
    cal = calibrate("dhash", f["paper"], f["doctor"], f["pos"], pos)
    S = similarity("dhash", f["paper"], f["paper"])
    n = len(items)
    ia, ib = np.where(np.triu(S > cal["auto_if_score_gt"], 1))
    dsu = DSU(n)
    for a, b in zip(ia, ib):
        dsu.union(int(a), int(b))
    info = {
        "max_distance_grouped": int(-cal["auto_if_score_gt"] - 1),
        "closest_known_different_distance": int(-cal["auto_if_score_gt"]),
        "n_known_different_pairs": cal["n_negative_pairs"],
        "false_match_rate_95ci_upper": cal["false_match_rate_95ci_upper_rule_of_three"],
        "grouped_pairs": int(len(ia)),
    }
    return np.array([dsu.find(i) for i in range(n)]), info


def copies_across(files: pd.DataFrame, key: str, split: str, others: tuple) -> tuple[int, int]:
    ref = set(files.loc[files["split"].isin(others), key])
    sub = files[files["split"] == split]
    return int(sub[key].isin(ref).sum()), int(len(sub))


def audit(source: Path, work: Path) -> dict:
    files, items = build_items(scan(source, SPLITS))
    doctor = scan(source, ("test2",))
    out: dict = {}

    # --- External clinical set (Section 1)
    sizes = Counter()
    for p in doctor["path"]:
        with Image.open(p) as im:
            sizes[f"{im.width}x{im.height}"] += 1
    out["clinical_set"] = {
        "images": int(len(doctor)),
        "per_class": doctor["label"].value_counts().sort_index().to_dict(),
        "most_common_size": sizes.most_common(1)[0],
    }

    # --- Files as released (Section 2.1-2.3)
    per = files.groupby(["label", "split"]).size().unstack(fill_value=0)[list(SPLITS)]
    per_class_total = per.sum(axis=1).to_dict()
    six = {k: v for k, v in REPORTED.items() if k != "psoriatic_arthritis"}
    out["released"] = {
        "files": int(len(files)),
        "per_split": files["split"].value_counts().reindex(SPLITS).to_dict(),
        "per_class_and_split": {c: per.loc[c].to_dict() for c in per.index},
        "per_class_total": per_class_total,
        "train_per_class_range": [int(per["train"].min()), int(per["train"].max())],
        "matches_reported_six_classes": all(per_class_total.get(k) == v for k, v in six.items()),
        "reported_seven_class_sum": sum(REPORTED.values()),
        "reported_total": REPORTED_TOTAL,
        "reported_splits_sum": sum(REPORTED_SPLITS.values()),
        **file_checks(files),
    }

    # --- Exact copies (Section 2.4)
    md5_sizes = files.groupby("md5").size()
    t_md5 = copies_across(files, "md5", "test", ("train", "val"))
    v_md5 = copies_across(files, "md5", "val", ("train",))
    big = md5_sizes.idxmax()
    example = files[files["md5"] == big].sort_values(["split", "path"])
    out["exact_copies"] = {
        "distinct_files": int(files["md5"].nunique()),
        "redundant_files": int(len(files) - files["md5"].nunique()),
        "redundant_pct": pct(len(files) - files["md5"].nunique(), len(files)),
        "largest_group": int(md5_sizes.max()),
        "groups_by_size": md5_sizes.value_counts().sort_index().to_dict(),
        "test_with_copy_in_train_or_val": [t_md5[0], t_md5[1], pct(*t_md5)],
        "val_with_copy_in_train": [v_md5[0], v_md5[1], pct(*v_md5)],
        "largest_groups": [
            {"split_and_file": [f"{r.split}/{Path(r.path).name}" for r in g.sort_values(["split", "path"]).itertuples()],
             "labels": sorted(set(g["label"]))}
            for _, g in files.groupby("md5") if len(g) == md5_sizes.max()
        ],
    }

    # --- Transformed copies (Section 2.5)
    group_of_item, dinfo = dhash_groups(items, doctor, work)
    files["photo"] = group_of_item[files["item"].to_numpy()]
    t_any = copies_across(files, "photo", "test", ("train", "val"))
    v_any = copies_across(files, "photo", "val", ("train",))
    photo_sizes = files.groupby("photo").size()
    labels_per_photo = files.groupby("photo")["label"].nunique()
    conflict = set(labels_per_photo[labels_per_photo > 1].index)
    out["transformed_copies"] = {
        **dinfo,
        "distinct_photographs": int(files["photo"].nunique()),
        "photographs_in_more_than_one_split": int((files.groupby("photo")["split"].nunique() > 1).sum()),
        "largest_group_files": int(photo_sizes.max()),
        "test_with_any_copy_in_train_or_val": [t_any[0], t_any[1], pct(*t_any)],
        "val_with_any_copy_in_train": [v_any[0], v_any[1], pct(*v_any)],
        "distinct_photographs_per_class_excluding_conflicts":
            files[~files["photo"].isin(conflict)].groupby("label")["photo"].nunique().to_dict(),
    }

    # --- Conflicting labels (Section 2.6)
    cf = files[files["photo"].isin(conflict)]
    out["label_conflicts"] = {
        "photographs": len(conflict),
        "files": int(len(cf)),
        "label_combinations": sorted({"/".join(sorted(set(g["label"]))) for _, g in cf.groupby("photo")}),
    }

    # --- Resolution per class among distinct files (Section 2.7)
    it = items.assign(label=items["labels"].str.split(";").str[0])
    it["small"] = (it["w"] * it["h"]) <= THUMB_MAX_PIXELS
    res = it.groupby("label")["small"].agg(["sum", "count"])
    out["resolution"] = {
        "small_definition": "width x height <= 294 x 222 pixels",
        "per_class_small_of_distinct": {c: [int(r["sum"]), int(r["count"]), pct(int(r["sum"]), int(r["count"]))]
                                        for c, r in res.iterrows()},
    }
    return out


def summary(a: dict) -> str:
    r, e, t, c = a["released"], a["exact_copies"], a["transformed_copies"], a["label_conflicts"]
    lines = [
        f"Clinical set: {a['clinical_set']['images']} images {a['clinical_set']['per_class']}",
        f"Released: {r['files']} files {r['per_split']}; matches reported six-class sizes: {r['matches_reported_six_classes']}",
        f"  reported 7-class sum {r['reported_seven_class_sum']} vs reported total {r['reported_total']}",
        f"  formats {r['formats']} modes {r['modes']} files with EXIF {r['files_with_exif']}",
        f"Exact copies: {e['distinct_files']} distinct, {e['redundant_files']} redundant ({e['redundant_pct']}%), largest group {e['largest_group']}",
        f"  test with byte-identical copy in train/val: {e['test_with_copy_in_train_or_val']}",
        f"  val with byte-identical copy in train: {e['val_with_copy_in_train']}",
        f"Transformed copies (dHash <= {t['max_distance_grouped']}): {t['distinct_photographs']} photographs, "
        f"{t['photographs_in_more_than_one_split']} in >1 split, largest {t['largest_group_files']} files",
        f"  test with any copy in train/val: {t['test_with_any_copy_in_train_or_val']}",
        f"  val with any copy in train: {t['val_with_any_copy_in_train']}",
        f"  distinct photographs per class: {t['distinct_photographs_per_class_excluding_conflicts']}",
        f"Label conflicts: {c['photographs']} photographs, {c['files']} files {c['label_combinations']}",
        f"Small images per class: {a['resolution']['per_class_small_of_distinct']}",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=Path("./Psoriasis"))
    ap.add_argument("--out", type=Path, default=Path("./Psoriasis-C_work/audit"),
                    help="output folder; features are cached in <out>/features")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = audit(args.source, args.out)
    (args.out / "audit.json").write_text(json.dumps(result, indent=2, default=int))
    print(summary(result))
    print(f"\nWrote {args.out / 'audit.json'}")


if __name__ == "__main__":
    main()
