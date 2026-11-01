"""Build Psoriasis_unified by keeping the paper splits and adding test2.

Strategy
--------
1. Copy original ``train/``, ``val/``, and ``test/`` unchanged into the destination.
2. Split only the doctor set (``test2/``) with the **same proportions** as the
   original train/val/test sizes (stratified by class, fixed seed).
3. Copy those ``test2`` images into the matching destination splits.

Original paper images never move between splits. Only ``test2`` is distributed.

The manifest CSV lists every image in the unified tree: where it came from and
which split it landed in. That makes the merge auditable and easy to re-check
on another machine (without guessing from folder counts alone).

Example
-------
::

    python -m scripts.build_unified_dataset \\
        --source ./Psoriasis \\
        --dest ./Psoriasis_unified \\
        --seed 42
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classes import LABEL_MAPPING, PRETTY

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ORIGINAL_SPLITS = ("train", "val", "test")
SKIP_FOLDER_KEYS = {
    "scalp psoriasis",  # removed from the study; skip if anything remains
}


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def _folder_key(name: str) -> str:
    return " ".join(name.strip().lower().split())


def count_images_in_split(split_dir: Path) -> int:
    return sum(1 for p in split_dir.rglob("*") if _is_image(p))


def iter_class_images(split_dir: Path) -> list[tuple[Path, str, str]]:
    """Return (path, pretty_folder_name, label_key) for images under known classes.

    Class = first-level folder under the split. Files under a skipped folder
    name anywhere in the relative path (e.g. leftover Scalp) are ignored.
    """
    rows: list[tuple[Path, str, str]] = []
    if not split_dir.is_dir():
        return rows

    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        key = _folder_key(class_dir.name)
        if key in SKIP_FOLDER_KEYS:
            print(f"[skip] ignoring folder: {class_dir}")
            continue
        if key not in LABEL_MAPPING:
            print(f"[skip] unknown class folder under {split_dir.name}: {class_dir.name}")
            continue

        label = LABEL_MAPPING[key]
        pretty = PRETTY[label]
        for path in sorted(class_dir.rglob("*")):
            if not _is_image(path):
                continue
            rel_parts = path.relative_to(class_dir).parts[:-1]
            if any(_folder_key(part) in SKIP_FOLDER_KEYS for part in rel_parts):
                print(f"[skip] nested skipped folder: {path}")
                continue
            rows.append((path, pretty, label))
    return rows


def copy_original_splits(source: Path, dest: Path) -> list[dict]:
    """Copy train/val/test trees as-is. Returns manifest rows for those files."""
    manifest: list[dict] = []
    for split in ORIGINAL_SPLITS:
        src_split = source / split
        dst_split = dest / split
        if not src_split.is_dir():
            raise FileNotFoundError(f"Missing required split: {src_split}")

        if dst_split.exists():
            shutil.rmtree(dst_split)

        # Manifest from source paths, then copy tree.
        src_rows = iter_class_images(src_split)
        shutil.copytree(
            src_split,
            dst_split,
            ignore=shutil.ignore_patterns(".DS_Store", "Thumbs.db"),
        )

        for src_path, pretty, label in src_rows:
            rel = src_path.relative_to(src_split)
            dest_path = dst_split / rel
            manifest.append(
                {
                    "dest_filepath": str(dest_path.resolve()),
                    "dest_split": split,
                    "label": label,
                    "class_folder": pretty,
                    "source_dataset": "original",
                    "source_split": split,
                    "source_filepath": str(src_path.resolve()),
                }
            )
    return manifest


def original_split_ratios(source: Path) -> tuple[float, float, float]:
    counts = {s: count_images_in_split(source / s) for s in ORIGINAL_SPLITS}
    total = sum(counts.values())
    if total == 0:
        raise RuntimeError("Original train/val/test contain no images.")
    ratios = {s: counts[s] / total for s in ORIGINAL_SPLITS}
    print(
        "Original split sizes: "
        + ", ".join(f"{s}={counts[s]} ({ratios[s]:.1%})" for s in ORIGINAL_SPLITS)
    )
    return ratios["train"], ratios["val"], ratios["test"]


def split_test2(
    rows: list[tuple[Path, str, str]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[tuple[Path, str, str]]]:
    """Stratified assignment of test2 images into train/val/test."""
    if not rows:
        return {"train": [], "val": [], "test": []}

    labels = [r[2] for r in rows]
    idx = list(range(len(rows)))

    # First peel off the test portion (same relative size as original test).
    idx_rest, idx_test = train_test_split(
        idx,
        test_size=test_ratio,
        random_state=seed,
        stratify=labels,
    )

    # Split remainder into train/val with val/(train+val) = val_ratio/(train+val).
    rest_labels = [labels[i] for i in idx_rest]
    val_share_of_rest = val_ratio / (train_ratio + val_ratio)
    idx_train, idx_val = train_test_split(
        idx_rest,
        test_size=val_share_of_rest,
        random_state=seed,
        stratify=rest_labels,
    )

    out: dict[str, list[tuple[Path, str, str]]] = {"train": [], "val": [], "test": []}
    for i in idx_train:
        out["train"].append(rows[i])
    for i in idx_val:
        out["val"].append(rows[i])
    for i in idx_test:
        out["test"].append(rows[i])
    return out


def unique_dest_name(dest_dir: Path, source_path: Path) -> Path:
    """Avoid collisions with original filenames; normalize extension case."""
    stem = source_path.stem
    suffix = source_path.suffix.lower()
    candidate = dest_dir / f"doctor__{stem}{suffix}"
    n = 2
    while candidate.exists():
        candidate = dest_dir / f"doctor__{stem}_{n}{suffix}"
        n += 1
    return candidate


def copy_test2_into_splits(
    assignments: dict[str, list[tuple[Path, str, str]]],
    dest: Path,
) -> list[dict]:
    manifest: list[dict] = []
    for split, items in assignments.items():
        for src_path, pretty, label in items:
            dest_dir = dest / split / pretty
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = unique_dest_name(dest_dir, src_path)
            shutil.copy2(src_path, dest_path)
            manifest.append(
                {
                    "dest_filepath": str(dest_path.resolve()),
                    "dest_split": split,
                    "label": label,
                    "class_folder": pretty,
                    "source_dataset": "doctor_test2",
                    "source_split": "test2",
                    "source_filepath": str(src_path.resolve()),
                }
            )
    return manifest


def print_summary(dest: Path) -> None:
    print("\n=== Unified dataset counts ===")
    grand = 0
    for split in ORIGINAL_SPLITS:
        split_dir = dest / split
        by_class: Counter[str] = Counter()
        for _path, pretty, _label in iter_class_images(split_dir):
            by_class[pretty] += 1
        total = sum(by_class.values())
        grand += total
        print(f"\n{split}/ ({total})")
        for name in sorted(by_class):
            print(f"  {name}: {by_class[name]}")
    print(f"\nTOTAL: {grand}")


def build(source: Path, dest: Path, seed: int, force: bool) -> None:
    source = source.resolve()
    dest = dest.resolve()
    test2_dir = source / "test2"

    for split in ORIGINAL_SPLITS:
        if not (source / split).is_dir():
            raise FileNotFoundError(f"Missing {source / split}")
    if not test2_dir.is_dir():
        raise FileNotFoundError(f"Missing doctor set: {test2_dir}")

    if dest.exists() and any(dest.iterdir()) and not force:
        raise FileExistsError(
            f"Destination already exists and is not empty: {dest}\n"
            "Pass --force to replace it."
        )
    if dest.exists() and force:
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    print(f"Source: {source}")
    print(f"Dest:   {dest}")
    print(f"Seed:   {seed}")

    train_r, val_r, test_r = original_split_ratios(source)

    print("\nCopying original train/val/test (unchanged)...")
    manifest = copy_original_splits(source, dest)

    print("Collecting doctor test2 images...")
    test2_rows = iter_class_images(test2_dir)
    print(f"  usable test2 images: {len(test2_rows)}")
    by_label = Counter(label for _p, _pretty, label in test2_rows)
    for label, n in sorted(by_label.items()):
        print(f"    {label}: {n}")

    print("\nSplitting test2 with original proportions (stratified)...")
    assignments = split_test2(test2_rows, train_r, val_r, test_r, seed=seed)
    for split, items in assignments.items():
        print(f"  test2 -> {split}: {len(items)}")

    print("\nCopying test2 into unified splits...")
    manifest.extend(copy_test2_into_splits(assignments, dest))

    manifest_path = dest / "manifest.csv"
    pd.DataFrame(manifest).to_csv(manifest_path, index=False)
    print(f"\nWrote manifest: {manifest_path}")
    print(
        "  (manifest = one row per image: source path/dataset → destination split; "
        "use it to audit what was added from the doctor set)"
    )

    print_summary(dest)
    print("\nDone. Point config paths.dataset_dir at the dest folder for the next experiment.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Keep original Psoriasis train/val/test as-is; split doctor test2 with "
            "the same ratios and copy everything into Psoriasis_unified."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("./Psoriasis"),
        help="Root with train/, val/, test/, test2/ (default: ./Psoriasis)",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("./Psoriasis_unified"),
        help="Output root (default: ./Psoriasis_unified)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Split seed for test2 only")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace destination if it already exists",
    )
    args = parser.parse_args()
    build(args.source, args.dest, seed=args.seed, force=args.force)


if __name__ == "__main__":
    main()
