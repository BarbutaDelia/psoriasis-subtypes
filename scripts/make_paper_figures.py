"""Figures for the Psoriasis-C paper (dataset audit + cleaning pipeline).

Reads the working files written by ``scripts.build_psoriasis_c detect`` and writes
PDFs into ``auxiliary_docs/latex_paper/figures/``.

    python -m scripts.make_paper_figures
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.build_psoriasis_c import (  # noqa: E402
    DSU, EDITS, SEED, apply_edit, load_rgb, pair_similarity, scan, similarity, verify,
)

WORK = Path("Psoriasis-C_work")
OUT = Path("auxiliary_docs/latex_paper/figures")
EDIT_NAMES = {
    "resize50": "resize ×0.5", "jpeg40": "JPEG q40", "rot90": "rotate 90°", "rot180": "rotate 180°",
    "rot270": "rotate 270°", "hflip": "mirror", "transpose": "transpose", "color": "colour shift",
    "crop95": "crop 95%", "crop85": "crop 85%", "crop70": "crop 70%", "combo": "crop+rot+colour+JPEG",
    "shear20": "shear 0.2", "zoomin20": "zoom in ×1.2", "zoomout20": "zoom out ×0.8",
}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})


def _show(ax, im, title=None, color="black"):
    ax.imshow(im)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=7, color=color)


def _groups(items, pairs):
    d = DSU(len(items))
    for a, b in zip(pairs.loc[pairs["kind"] == "auto", "a"], pairs.loc[pairs["kind"] == "auto", "b"]):
        d.union(int(a), int(b))
    return np.array([d.find(i) for i in range(len(items))])


def fig_leak_example(files, items, pairs):
    """One test image and its copies (exact and transformed) in train/val."""
    g = _groups(items, pairs)
    files = files.assign(g=g[files["item"]])
    best = None
    for gid, df in files.groupby("g"):
        tests = df[df["split"] == "test"]
        if len(tests) != 1 or df["label"].nunique() > 1 or not 5 <= len(df) <= 8:
            continue
        t = tests.iloc[0]
        others = df.drop(t.name)
        n_ident = int((others["md5"] == t["md5"]).sum())
        n_trans = int((others["md5"] != t["md5"]).sum())
        if n_ident == 0 or n_trans == 0:
            continue
        score = (df["split"].nunique(), min(n_ident, n_trans), -len(df))
        if best is None or score > best[0]:
            best = (score, df, t)
    _, df, test_row = best
    rest = df.drop(test_row.name)
    rest = rest.assign(_ident=rest["md5"] != test_row["md5"], _split=rest["split"].map({"val": 0, "train": 1}))
    rest = rest.sort_values(["_ident", "_split", "path"])
    n = 1 + len(rest)
    fig, axes = plt.subplots(1, n, figsize=(1.15 * n, 1.45))
    _show(axes[0], Image.open(test_row["path"]).convert("RGB"),
          f"TEST\n{Path(test_row['path']).name}", color="#b30000")
    for ax, (_, r) in zip(axes[1:], rest.iterrows()):
        split = r["split"] if r["md5"] == test_row["md5"] else f"{r['split']}, transformed"
        _show(ax, Image.open(r["path"]).convert("RGB"), f"{split}\n{Path(r['path']).name}")
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "leak_example.pdf", bbox_inches="tight")
    plt.close(fig)
    return [Path(p).name for p in df["path"]]


def fig_label_conflict(files, items, pairs):
    g = _groups(items, pairs)
    files = files.assign(g=g[files["item"]])
    conf = files.groupby("g")["label"].nunique()
    gid = conf[conf > 1].index[0]
    df = files[files["g"] == gid]
    picks = df.groupby("label").head(1)
    fig, axes = plt.subplots(1, len(picks), figsize=(1.6 * len(picks), 1.7))
    for ax, (_, r) in zip(axes, picks.iterrows()):
        _show(ax, Image.open(r["path"]).convert("RGB"), f"{r['split']} / {r['label']}\n{Path(r['path']).name}")
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "label_conflict.pdf", bbox_inches="tight")
    plt.close(fig)
    return list(picks["path"])


def fig_synthetic_edits(items, pos):
    item = int(pos["item"].iloc[0])
    src = load_rgb(items.at[item, "path"])
    fig, axes = plt.subplots(2, 8, figsize=(8.0, 2.3))
    _show(axes[0, 0], src, "original")
    rows = pos[pos["item"] == item].reset_index()
    for ax, r in zip(axes.ravel()[1:], rows.itertuples()):
        rng = np.random.default_rng([SEED, r.item, int(r.index)])
        _show(ax, apply_edit(src, r.edit, rng), EDIT_NAMES[r.edit])
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "synthetic_edits.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_dhash_calibration(pos, cal):
    P = np.load(WORK / "features" / "dhash_paper.npy")
    D = np.load(WORK / "features" / "dhash_doctor.npy")
    Q = np.load(WORK / "features" / "dhash_pos.npy")
    neg = -similarity("dhash", P, D).ravel()
    posd = -pair_similarity("dhash", P[pos["item"].to_numpy()], Q)
    ff = pos["full_frame"].to_numpy()
    thr = -cal["dhash"]["auto_if_score_gt"] - 1
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    bins = np.arange(0, 257, 4)
    ax.hist(neg, bins=bins, density=True, alpha=0.6, color="#4c72b0", label=f"known-different (n={len(neg):,})")
    ax.hist(posd[ff], bins=bins, density=True, alpha=0.6, color="#dd8452", label=f"known copies, full frame (n={ff.sum():,})")
    ax.axvline(thr + 0.5, color="black", lw=0.8, ls="--")
    ax.text(thr + 3, ax.get_ylim()[1] * 0.85, f"auto ≤ {thr:.0f}", fontsize=7)
    ax.set_xlabel("dHash Hamming distance (min. over 8 rotations/flips)")
    ax.set_ylabel("density")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "dhash_calibration.pdf", bbox_inches="tight")
    plt.close(fig)
    return {"min_negative_distance": int(neg.min()), "max_full_frame_positive_distance": int(posd[ff].max())}


def fig_logo_match(items, cal):
    """Two different photos matched mostly through a shared logo/watermark."""
    import cv2

    top = cal["sift"].get("top_negative_pairs")
    if not top:
        return None
    a_path, b_path, n_inl = top[0]
    F = pickle.loads((WORK / "features" / "sift_paper.pkl").read_bytes())
    idx = {p: i for i, p in enumerate(items["path"])}
    fa, fb = F[idx[a_path]], F[idx[b_path]]
    bf = cv2.BFMatcher(cv2.NORM_L2)
    pa, da, (wa, ha) = fa[0]
    best = None
    for v, (pb, db, (wb, hb)) in enumerate(fb):
        one = {}
        for p in bf.knnMatch(da, db, k=2):
            if len(p) == 2 and p[0].distance < 0.75 * p[1].distance:
                x = p[0]
                if x.trainIdx not in one or x.distance < one[x.trainIdx].distance:
                    one[x.trainIdx] = x
        m = list(one.values())
        if len(m) < 3:
            continue
        A, B = pa[[x.queryIdx for x in m]], pb[[x.trainIdx for x in m]]
        M, mask = cv2.estimateAffine2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        if M is not None and (best is None or mask.sum() > best[0]):
            best = (int(mask.sum()), A[mask.ravel() == 1], B[mask.ravel() == 1], v, (wb, hb))
    if best is None:
        return None
    _, A, B, v, (wb, hb) = best

    def prep(path, mirror, size):
        im = np.asarray(Image.open(path).convert("RGB").resize(size))
        return im[:, ::-1] if mirror else im

    ia, ib = prep(a_path, False, (wa, ha)), prep(b_path, v == 1, (wb, hb))
    h = max(ia.shape[0], ib.shape[0])
    canvas = np.full((h, ia.shape[1] + ib.shape[1] + 10, 3), 255, np.uint8)
    canvas[: ia.shape[0], : ia.shape[1]] = ia
    canvas[: ib.shape[0], ia.shape[1] + 10:] = ib
    fig, ax = plt.subplots(figsize=(4.2, 1.9))
    _show(ax, canvas)
    for (x1, y1), (x2, y2) in zip(A, B):
        ax.plot([x1, x2 + ia.shape[1] + 10], [y1, y2], color="#2ca02c", lw=0.4, alpha=0.7)
    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / "logo_match.pdf", bbox_inches="tight")
    plt.close(fig)
    return {"a": a_path, "b": b_path, "inliers": n_inl}


def fig_gradcam(run="runs/exp05_psoriasis_c_balanced_seed42"):
    """Grad-CAM examples of the exp05 model, chosen by fixed rules from the run_gradcam outputs.

    Row 1: the first four plaque photos predicted as nail (doctor set).
    Row 2: the two misclassified inverse photos with the least heat in the central half
    (doctor set), and the first two correct predictions on the Psoriasis-C test split.
    """
    from tensorflow import keras
    from scripts.run_gradcam import gradcam, last_conv_layer, load_input, upsample
    from src.io_utils import load_classes

    run = Path(run)
    model = keras.models.load_model(str(run / "models" / "inceptionv3_best.keras"))
    classes = load_classes(run / "models" / "inceptionv3_classes.json")
    size = int(model.input_shape[1])
    grad_model = keras.Model(model.inputs, [model.get_layer(last_conv_layer(model)).output, model.output])
    doc = Path(str(run) + "_doctor") / "gradcam"
    nail = pd.read_csv(doc / "errors_true-plaque_pred-nail_n12_target-pred" / "gradcam.csv").head(4)
    inv = pd.read_csv(doc / "errors_true-inverse_n12_target-pred" / "gradcam.csv").nsmallest(2, "center_share")
    test = pd.read_csv(run / "gradcam" / "random_n4_target-pred" / "gradcam.csv")
    test = test[test["true"] == test["pred"]].head(2)
    rows = [("Clinical set", r) for r in nail.itertuples()] + [("Clinical set", r) for r in inv.itertuples()] \
        + [("Psoriasis-C test", r) for r in test.itertuples()]
    fig, axes = plt.subplots(2, 4, figsize=(8.0, 4.9))
    for ax, (src, r) in zip(axes.ravel(), rows):
        x = load_input(r.filepath, size)
        cam = upsample(gradcam(grad_model, x, classes.index(r.pred)), size)
        ax.imshow(x)
        ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax.set_title(f"{src}\ntrue: {r.true}\npredicted: {r.pred}", fontsize=7)
        ax.axis("off")
    fig.tight_layout(pad=0.3, h_pad=1.0)
    fig.savefig(OUT / "gradcam_examples.pdf", bbox_inches="tight")
    plt.close(fig)
    return [r.filepath.split("/")[-1] for _, r in rows]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = pd.read_csv(WORK / "files.csv")
    items = pd.read_csv(WORK / "items.csv")
    pairs = pd.read_csv(WORK / "pairs.csv", keep_default_na=False)
    pos = pd.read_csv(WORK / "positives.csv")
    cal = json.loads((WORK / "calibration.json").read_text())
    info = {
        "leak_example": fig_leak_example(files, items, pairs),
        "label_conflict": fig_label_conflict(files, items, pairs),
        "dhash_calibration": fig_dhash_calibration(pos, cal),
        "logo_match": fig_logo_match(items, cal),
    }
    fig_synthetic_edits(items, pos)
    (OUT / "figures_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    if "--only-gradcam" in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        print(fig_gradcam())
    else:
        main()
