"""
Example::

    python -m scripts.build_psoriasis_c detect
    python -m scripts.build_psoriasis_c build
    python -m scripts.build_psoriasis_c leaktest
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps
from scipy.fft import dctn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classes import CLASSES, LABEL_MAPPING, PRETTY

SEED = 42
SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
EMB_SIZE = 224
N_POS_SOURCES = 150  # paper images used to synthesise known copies
POS_RECALL = 0.99  # review threshold catches this share of known copies
AUDIT_SIZE = 100  # random auto-grouped pairs re-checked manually
DOCTOR_LONG_SIDE = 720  # doctor photos degraded to paper resolution for negatives
DOCTOR_JPEG_Q = 85

# (name, keeps the full frame?)  Hash thresholds use only full-frame edits.
EDITS = [
    ("resize50", True), ("jpeg40", True), ("rot90", True), ("rot180", True),
    ("rot270", True), ("hflip", True), ("transpose", True), ("color", True),
    ("crop95", False), ("crop85", False), ("crop70", False), ("combo", False),
    # The paper's augmentations (rotation, zoom, horizontal flip, shear), Keras-style with
    # edge-replicating fill. Shear factor 0.2 (~11 deg) is a deliberately strong setting.
    ("shear20", False), ("zoomin20", False), ("zoomout20", False),
]

# Cleaning methods vs leak-test methods (must differ).
CLEAN_METHODS = ("dhash", "inception")
# Only hashes may group automatically. CNN similarity merged visually similar but
# different photos (e.g. DermNet nail thumbnails of different patients) above a
# threshold calibrated on doctor-vs-paper pairs, so embeddings only propose candidates.
AUTO_METHODS = ("dhash",)
LEAK_METHODS = ("phash", "efficientnet")


# --------------------------------------------------------------------------- data

def _key(name: str) -> str:
    return " ".join(name.strip().lower().split())


def scan(root: Path, splits) -> pd.DataFrame:
    rows = []
    for split in splits:
        for class_dir in sorted(p for p in (root / split).iterdir() if p.is_dir()):
            label = LABEL_MAPPING.get(_key(class_dir.name))
            if label is None:
                continue
            for p in sorted(class_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    rows.append({"path": str(p), "split": split, "label": label})
    return pd.DataFrame(rows)


def build_items(files: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collapse byte-identical files (same MD5) into items."""
    md5s, sizes, bytes_ = [], [], []
    for p in files["path"]:
        data = Path(p).read_bytes()
        md5s.append(hashlib.md5(data).hexdigest())
        with Image.open(io.BytesIO(data)) as im:
            sizes.append(im.size)
        bytes_.append(len(data))
    files = files.assign(md5=md5s, w=[s[0] for s in sizes], h=[s[1] for s in sizes], nbytes=bytes_)
    items = (
        files.groupby("md5", sort=True)
        .agg(path=("path", "min"), labels=("label", lambda s: ";".join(sorted(set(s)))),
             n_files=("path", "size"), w=("w", "first"), h=("h", "first"), nbytes=("nbytes", "first"))
        .reset_index()
    )
    items.insert(0, "item", range(len(items)))
    files = files.merge(items[["md5", "item"]], on="md5")
    return files, items


# ---------------------------------------------------------------------- images

def load_rgb(path: str, degrade: bool = False) -> Image.Image:
    im = Image.open(path)
    if degrade:
        im.draft("RGB", (DOCTOR_LONG_SIDE * 2, DOCTOR_LONG_SIDE * 2))
    im = im.convert("RGB")
    if degrade:
        im.thumbnail((DOCTOR_LONG_SIDE, DOCTOR_LONG_SIDE), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=DOCTOR_JPEG_Q)
        im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return im


def _jpeg(im: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def _crop(im: Image.Image, frac: float, rng) -> Image.Image:
    w, h = im.size
    cw, ch = max(1, int(w * frac)), max(1, int(h * frac))
    x, y = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    return im.crop((x, y, x + cw, y + ch))


def _color(im: Image.Image) -> Image.Image:
    im = ImageEnhance.Brightness(im).enhance(1.15)
    im = ImageEnhance.Contrast(im).enhance(0.85)
    return ImageEnhance.Color(im).enhance(1.2)


def _affine(im: Image.Image, M: np.ndarray, center_shift: bool) -> Image.Image:
    """Affine warp about the image centre, same output size, edge-replicating fill."""
    import cv2

    a = np.asarray(im)
    h, w = a.shape[:2]
    if center_shift:
        c = np.array([w / 2, h / 2], np.float32)
        M = M.copy()
        M[:, 2] = c - M[:, :2] @ c
    return Image.fromarray(cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))


def apply_edit(im: Image.Image, name: str, rng) -> Image.Image:
    if name == "resize50":
        return im.resize((max(1, im.width // 2), max(1, im.height // 2)), Image.LANCZOS)
    if name == "jpeg40":
        return _jpeg(im, 40)
    if name.startswith("rot"):
        return im.rotate(int(name[3:]), expand=True)
    if name == "hflip":
        return ImageOps.mirror(im)
    if name == "transpose":
        return im.transpose(Image.TRANSPOSE)
    if name == "color":
        return _color(im)
    if name.startswith("crop"):
        return _crop(im, int(name[4:]) / 100, rng)
    if name == "shear20":
        return _affine(im, np.array([[1, 0.2, 0], [0, 1, 0]], np.float32), center_shift=True)
    if name in ("zoomin20", "zoomout20"):
        z = 1.2 if name == "zoomin20" else 0.8
        return _affine(im, np.array([[z, 0, 0], [0, z, 0]], np.float32), center_shift=True)
    if name == "combo":
        return _jpeg(_color(_crop(im, 0.8, rng).rotate(90, expand=True)), 60)
    raise ValueError(name)


def positive_specs(items: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    src = np.sort(rng.choice(len(items), size=min(N_POS_SOURCES, len(items)), replace=False))
    return pd.DataFrame(
        [{"item": int(i), "edit": e, "full_frame": ff} for i in src for e, ff in EDITS]
    )


def iter_set(name: str, items: pd.DataFrame, doctor: pd.DataFrame, pos: pd.DataFrame):
    if name == "paper":
        for p in items["path"]:
            yield load_rgb(p)
    elif name == "doctor":
        for p in doctor["path"]:
            yield load_rgb(p, degrade=True)
    elif name == "pos":
        for k, r in enumerate(pos.itertuples()):
            rng = np.random.default_rng([SEED, r.item, k])
            yield apply_edit(load_rgb(items.at[r.item, "path"]), r.edit, rng)


# -------------------------------------------------------------------- features

def dihedral(im: Image.Image) -> list[Image.Image]:
    out = []
    for k in range(4):
        r = im.rotate(90 * k, expand=True)
        out += [r, ImageOps.mirror(r)]
    return out


def dhash(im: Image.Image) -> np.ndarray:
    a = np.asarray(im.convert("L").resize((17, 16), Image.LANCZOS), dtype=np.float32)
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel())


def phash(im: Image.Image) -> np.ndarray:
    a = np.asarray(im.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float32)
    c = dctn(a, norm="ortho")[:8, :8].ravel()
    return np.packbits(c > np.median(c[1:]))


HASHES = {"dhash": dhash, "phash": phash}
MODELS = {
    "inception": ("InceptionV3", "inception_v3"),
    "efficientnet": ("EfficientNetB0", "efficientnet"),
}


def hash_features(method: str, images) -> np.ndarray:
    fn = HASHES[method]
    return np.stack([np.stack([fn(v) for v in dihedral(im)]) for im in images])


class Embedder:
    """ImageNet CNN, global-average-pooled, averaged over the 8 rotations/flips."""

    def __init__(self, method: str, allow_download: bool):
        import tensorflow as tf

        cls_name, mod_name = MODELS[method]
        app = getattr(tf.keras.applications, cls_name)
        if not allow_download and not _weights_cached(method):
            raise RuntimeError(
                f"ImageNet weights for {cls_name} are not cached in ~/.keras/models. "
                "Re-run with --allow-download to fetch them."
            )
        self.model = app(include_top=False, weights="imagenet", pooling="avg",
                         input_shape=(EMB_SIZE, EMB_SIZE, 3))
        self.pre = getattr(tf.keras.applications, mod_name).preprocess_input

    def __call__(self, images, batch: int = 16) -> np.ndarray:
        out, buf = [], []

        def flush():
            x = np.concatenate(buf).astype(np.float32)
            f = self.model.predict_on_batch(self.pre(x))
            f = f.reshape(len(buf), 8, -1).mean(1)
            out.append(f / np.linalg.norm(f, axis=1, keepdims=True))
            buf.clear()

        for im in images:
            a = np.asarray(im.resize((EMB_SIZE, EMB_SIZE), Image.BILINEAR), dtype=np.float32)
            v = [np.rot90(a, k) for k in range(4)]
            buf.append(np.stack(v + [x[:, ::-1] for x in v]))
            if len(buf) == batch:
                flush()
        if buf:
            flush()
        return np.concatenate(out)


def _weights_cached(method: str) -> bool:
    d = Path.home() / ".keras" / "models"
    pat = {"inception": "inception_v3*notop*", "efficientnet": "efficientnetb0*notop*"}[method]
    return d.is_dir() and any(d.glob(pat))


def features(method, set_name, items, doctor, pos, work: Path, allow_download=False):
    cache = work / "features" / f"{method}_{set_name}.npy"
    if cache.exists():
        return np.load(cache)
    print(f"  computing {method} features for {set_name} ...", flush=True)
    images = iter_set(set_name, items, doctor, pos)
    if method in HASHES:
        f = hash_features(method, images)
    else:
        f = Embedder(method, allow_download)(images)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, f)
    return f


def similarity(method: str, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Higher = more similar. Hashes: minus the Hamming distance (min over B's 8 variants)."""
    if method not in HASHES:
        return A @ B.T
    out = np.empty((len(A), len(B)), dtype=np.int16)
    for s in range(0, len(A), 256):
        a = A[s:s + 256, 0][:, None, :]
        d = None
        for t in range(8):
            dt = np.bitwise_count(a ^ B[None, :, t, :]).sum(-1, dtype=np.int16)
            d = dt if d is None else np.minimum(d, dt)
        out[s:s + 256] = -d
    return out


def pair_similarity(method: str, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Row-wise similarity of A[i] (original) vs B[i] (edited copy)."""
    if method not in HASHES:
        return (A * B).sum(1)
    return -np.bitwise_count(A ^ B[:, :1, :]).sum(-1, dtype=np.int16).min(1)


# ----------------------------------------------------------------- calibration

def calibrate(method, paper, doctor_f, pos_f, pos: pd.DataFrame) -> dict:
    neg = similarity(method, paper, doctor_f)
    posv = pair_similarity(method, paper[pos["item"].to_numpy()], pos_f)
    relevant = pos["full_frame"].to_numpy() if method in HASHES else np.ones(len(pos), bool)
    auto = float(neg.max())  # auto-match only ABOVE every known-different pair
    review = float(np.quantile(posv[relevant], 1 - POS_RECALL, method="lower"))
    per_edit = {}
    for e, _ in EDITS:
        m = (pos["edit"] == e).to_numpy()
        per_edit[e] = {"auto": float((posv[m] > auto).mean()), "review_or_auto": float(((posv[m] > auto) | (posv[m] >= review)).mean())}
    n_neg = int(neg.size)
    return {
        "method": method,
        "score": "minus Hamming distance (256-bit dHash / 64-bit pHash)" if method in HASHES else "cosine similarity",
        "auto_if_score_gt": auto,
        "review_if_score_ge": review,
        "n_negative_pairs": n_neg,
        "negatives_at_or_above_review": int((neg >= review).sum()),
        "false_match_rate_95ci_upper_rule_of_three": 3 / n_neg,
        "n_positive_pairs": int(len(pos)),
        "n_positive_pairs_for_review_threshold": int(relevant.sum()),
        "positive_recall_per_edit": per_edit,
    }


# ------------------------------------------------------------------ union-find

class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


# ------------------------------------------------------- keypoint verification
#
# SIFT (Lowe 2004) + ratio test 0.75 + one-to-one matches + RANSAC affine
# transform (Fischler & Bolles 1981; affine so that shear/zoom copies fit), also against the mirrored image. A pair counts
# as geometrically verified when it has MORE inliers than every known-different pair
# from inside the paper set (see calibrate_sift: shared DermNet logos inflate inliers).

SIFT_LONG_SIDE = 600
SIFT_RATIO = 0.75
SIFT_RANSAC_PX = 5.0
SIFT_SCALE_RANGE = (0.2, 5.0)  # both singular values; rejects degenerate fits (all points -> one)
SIFT_NEG_PAIRS = 20000  # within-paper known-different pairs for the keypoint threshold


def sift_features(images) -> list:
    import cv2

    sift = cv2.SIFT_create(nfeatures=1000)
    out = []
    for im in images:
        a = np.asarray(im.convert("L"))
        h, w = a.shape
        s = SIFT_LONG_SIDE / max(h, w)
        a = cv2.resize(a, (max(1, round(w * s)), max(1, round(h * s))),
                       interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        views = []
        for img in (a, np.ascontiguousarray(a[:, ::-1])):
            kp, d = sift.detectAndCompute(img, None)
            views.append((np.float32([k.pt for k in kp]).reshape(-1, 2), d, img.shape[::-1]))
        out.append(views)
    return out


def sift_cached(set_name, items, doctor, pos, work: Path) -> list:
    import pickle

    cache = work / "features" / f"sift_{set_name}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    print(f"  computing sift features for {set_name} ...", flush=True)
    f = sift_features(iter_set(set_name, items, doctor, pos))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(f))
    return f


_BF = None


def verify(fa, fb) -> tuple[int, float]:
    """(inliers, convex-hull coverage of inliers in A) — best over B and mirrored B."""
    import cv2

    global _BF
    _BF = _BF or cv2.BFMatcher(cv2.NORM_L2)
    pa, da, (wa, ha) = fa[0]
    best = (0, 0.0)
    if da is None or len(da) < 2:
        return best
    for pb, db, _ in fb:
        if db is None or len(db) < 2:
            continue
        one = {}
        for p in _BF.knnMatch(da, db, k=2):
            if len(p) == 2 and p[0].distance < SIFT_RATIO * p[1].distance:
                x = p[0]
                if x.trainIdx not in one or x.distance < one[x.trainIdx].distance:
                    one[x.trainIdx] = x
        m = list(one.values())
        if len(m) < 3:
            continue
        A = pa[[x.queryIdx for x in m]]
        B = pb[[x.trainIdx for x in m]]
        M, mask = cv2.estimateAffine2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=SIFT_RANSAC_PX)
        if M is None or not np.isfinite(M).all():
            continue
        sv = np.linalg.svd(M[:, :2], compute_uv=False)
        if not (SIFT_SCALE_RANGE[0] <= sv.min() and sv.max() <= SIFT_SCALE_RANGE[1]):
            continue
        Ai = A[mask.ravel() == 1]
        cov = float(cv2.contourArea(cv2.convexHull(Ai)) / (wa * ha)) if len(Ai) >= 3 else 0.0
        best = max(best, (int(mask.sum()), cov))
    return best


def calibrate_sift(F, items, pos, work, cand_thr: float) -> dict:
    """Keypoint threshold from known-different pairs INSIDE the paper set.

    Doctor photos carry no DermNet watermark/logo, but many paper images do, and a shared
    logo alone gives different photos up to ~100 inliers. So negatives are random paper
    pairs that the candidate stage already classes as different (InceptionV3 similarity
    below its candidate threshold): different photos that do share the watermarks.
    """
    E = np.load(work / "features" / "inception_paper.npy")
    rng = np.random.default_rng(SEED)
    n = len(items)
    a, b = rng.integers(0, n, 4 * SIFT_NEG_PAIRS), rng.integers(0, n, 4 * SIFT_NEG_PAIRS)
    keep = (a != b) & ((E[a] * E[b]).sum(1) < cand_thr)
    a, b = a[keep][:SIFT_NEG_PAIRS], b[keep][:SIFT_NEG_PAIRS]
    neg = np.array([verify(F["paper"][i], F["paper"][j])[0] for i, j in zip(a, b)])
    posv = np.array([verify(F["paper"][r.item], F["pos"][k])[0] for k, r in enumerate(pos.itertuples())])
    min_inl = int(neg.max())  # verified only ABOVE every known-different pair
    ok = posv > min_inl
    per_edit = {e: float(ok[(pos["edit"] == e).to_numpy()].mean()) for e, _ in EDITS}
    small = ((items["w"] * items["h"]) <= 294 * 222).to_numpy()[pos["item"].to_numpy()]
    top = np.argsort(-neg)[:10]
    return {
        "method": "sift_ransac",
        "verified_if_inliers_gt": min_inl,
        "n_negative_pairs": int(len(neg)),
        "negative_pairs": "random paper x paper pairs below the InceptionV3 candidate threshold",
        "top_negative_pairs": [[items.at[int(a[k]), "path"], items.at[int(b[k]), "path"], int(neg[k])] for k in top],
        "false_match_rate_95ci_upper_rule_of_three": 3 / len(neg),
        "positive_verified_per_edit": per_edit,
        "positive_verified_all": float(ok.mean()),
        "positive_verified_thumbnails": float(ok[small].mean()),
        "positive_verified_larger": float(ok[~small].mean()),
    }, posv


# ---------------------------------------------------------------------- detect

def cmd_detect(args):
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    files, items = build_items(scan(args.source, SPLITS))
    doctor = scan(args.source, ("test2",))
    pos = positive_specs(items)
    print(f"Paper files: {len(files)}  unique (MD5): {len(items)}  doctor negatives: {len(doctor)}")
    files.to_csv(work / "files.csv", index=False)
    items.to_csv(work / "items.csv", index=False)
    pos.to_csv(work / "positives.csv", index=False)

    cal, sims, pos_scores = {}, {}, {}
    for m in CLEAN_METHODS:
        f = {s: features(m, s, items, doctor, pos, work) for s in ("paper", "doctor", "pos")}
        cal[m] = calibrate(m, f["paper"], f["doctor"], f["pos"], pos)
        sims[m] = similarity(m, f["paper"], f["paper"])
        pos_scores[m] = pair_similarity(m, f["paper"][pos["item"].to_numpy()], f["pos"])
    F = {s: sift_cached(s, items, doctor, pos, work) for s in ("paper", "doctor", "pos")}
    cal["sift"], pos_sift = calibrate_sift(F, items, pos, work, cal["inception"]["review_if_score_ge"])
    (work / "calibration.json").write_text(json.dumps(cal, indent=2))

    # 1) Automatic: dHash only.
    n = len(items)
    iu = np.triu_indices(n, 1)
    auto = sims["dhash"][iu] > cal["dhash"]["auto_if_score_gt"]
    dsu = DSU(n)
    for a, b in zip(iu[0][auto], iu[1][auto]):
        dsu.union(int(a), int(b))
    group = np.array([dsu.find(i) for i in range(n)])

    # 2) Candidates: InceptionV3 similarity, then SIFT verification; one pair per group pair.
    cand = (sims["inception"][iu] >= cal["inception"]["review_if_score_ge"]) & ~auto
    cand &= group[iu[0]] != group[iu[1]]
    ca, cb = iu[0][cand], iu[1][cand]
    print(f"  verifying {len(ca)} candidate pairs with SIFT ...", flush=True)
    ver = np.array([verify(F["paper"][a], F["paper"][b]) for a, b in zip(ca, cb)]).reshape(-1, 2)
    ok = ver[:, 0] > cal["sift"]["verified_if_inliers_gt"]
    rev = pd.DataFrame({"a": ca[ok], "b": cb[ok], "inliers": ver[ok, 0], "coverage": ver[ok, 1]})
    rev["ga"], rev["gb"] = group[rev["a"]], group[rev["b"]]
    rev["gpair"] = [f"{min(x, y)}-{max(x, y)}" for x, y in zip(rev["ga"], rev["gb"])]
    rev = rev.sort_values("inliers", ascending=False).drop_duplicates("gpair")
    rev["kind"] = "review"

    # Recall on known copies of the whole cascade.
    p_auto = pos_scores["dhash"] > cal["dhash"]["auto_if_score_gt"]
    p_sift = pos_sift > cal["sift"]["verified_if_inliers_gt"]
    p_cand = pos_scores["inception"] >= cal["inception"]["review_if_score_ge"]
    p_found = p_auto | (p_cand & p_sift)

    auto_df = pd.DataFrame({"a": iu[0][auto], "b": iu[1][auto], "kind": "auto"})
    auto_df["ga"] = group[auto_df["a"]]
    auto_df["gb"] = auto_df["ga"]
    pairs = pd.concat([auto_df, rev.drop(columns="gpair")], ignore_index=True)
    pairs["score_dhash"] = sims["dhash"][pairs["a"], pairs["b"]]
    pairs["score_inception"] = sims["inception"][pairs["a"], pairs["b"]]
    for c in ("a", "b"):
        pairs[f"{c}_path"] = items.loc[pairs[c], "path"].to_numpy()
        pairs[f"{c}_labels"] = items.loc[pairs[c], "labels"].to_numpy()

    rng = np.random.default_rng(SEED)
    auto_rows = pairs.index[pairs["kind"] == "auto"].to_numpy()
    audit = rng.choice(auto_rows, size=min(AUDIT_SIZE, len(auto_rows)), replace=False)
    pairs["audit"] = pairs.index.isin(audit)
    # Candidate ("linked") pairs are not reviewed: both images are kept and forced into
    # the same split. Only the random audit of automatic removals is reviewed.
    pairs.loc[pairs["kind"] == "review", "kind"] = "linked"
    order = list(rng.permutation(audit))
    pairs["pair_id"] = ""
    pairs.loc[order, "pair_id"] = [f"P{i:05d}" for i in range(1, len(order) + 1)]
    pairs.to_csv(work / "pairs.csv", index=False)
    write_review_html(work, pairs.loc[order])

    summary = {
        "paper_files": len(files), "unique_md5": n,
        "groups_after_dhash": int(len(set(group))),
        "dhash_groups_with_conflicting_labels": int(pd.Series(items["labels"]).groupby(group).agg(
            lambda s: len(set(";".join(s).split(";"))) > 1).sum()),
        "known_copies_found_auto": float(p_auto.mean()),
        "known_copies_found_auto_or_review": float(p_found.mean()),
        "known_copies_found_per_edit": {e: float(p_found[(pos["edit"] == e).to_numpy()].mean()) for e, _ in EDITS},
        "auto_pairs": int(auto.sum()), "inception_candidates": int(len(ca)),
        "sift_verified_pairs": int(ok.sum()), "linked_pairs_group_level": int(len(rev)),
        "audit_pairs_to_review": len(order),
    }
    (work / "detect_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nReview page: {work / 'review.html'}")


REVIEW_JS = """
const KEY = 'psoriasis_c_audit_v1';
let dec = {}; try { dec = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) {}
let i = 0;
const par = {};
function find(x) { while (par[x] !== undefined && par[x] !== x) x = par[x]; return x; }
function rebuild() {
  for (const k in par) delete par[k];
  PAIRS.forEach(p => { if (!p.audit && dec[p.id] === 'yes') { const a = find(p.ga), b = find(p.gb); if (a !== b) par[a] = b; } });
}
function implied(p) { return !p.audit && !dec[p.id] && find(p.ga) === find(p.gb); }
function open(p) { return !dec[p.id] && !implied(p); }
function save() { try { localStorage.setItem(KEY, JSON.stringify(dec)); } catch (e) {} }
function show() {
  rebuild();
  const p = PAIRS[i];
  document.getElementById('a').src = p.a; document.getElementById('b').src = p.b;
  document.getElementById('ad').textContent = p.ad; document.getElementById('bd').textContent = p.bd;
  document.getElementById('pid').textContent = p.id + '  (' + (i + 1) + ' / ' + PAIRS.length + ')';
  document.getElementById('cur').textContent = dec[p.id] ? 'current: ' + dec[p.id] : (implied(p) ? 'implied by earlier answers' : '');
  document.getElementById('prog').textContent = PAIRS.filter(open).length + ' left to decide';
  document.getElementById('stop').textContent = stopInfo();
}
const STOP = 58;
function stopInfo() {
  const R = PAIRS.filter(p => p.rank > 0).sort((a, b) => a.rank - b.rank);
  if (!R.length) return '';
  let run = 0, reviewed = 0;
  for (const p of R) {
    const d = dec[p.id];
    if (!d) break;
    reviewed++;
    if (d === 'no' || d === 'scene') run++; else run = 0;
    if (run >= STOP) return 'STOPPING RULE REACHED after ' + reviewed + ' ranked pairs. You can stop and export.';
  }
  return 'Ranked leak pairs: ' + reviewed + ' / ' + R.length + ' reviewed in order. Consecutive "different": ' + run + ' / ' + STOP + ' (stop at ' + STOP + ').';
}
function nextOpen() { rebuild(); const j = PAIRS.findIndex((p, k) => k > i && open(p)); const k = j >= 0 ? j : PAIRS.findIndex(open); if (k >= 0) i = k; show(); }
function set(d) { dec[PAIRS[i].id] = d; save(); nextOpen(); }
function go(k) { i = Math.max(0, Math.min(PAIRS.length - 1, i + k)); show(); }
function exportCsv() {
  rebuild();
  const lines = ['pair_id,decision'].concat(PAIRS.map(p => dec[p.id] ? p.id + ',' + dec[p.id] : (implied(p) ? p.id + ',implied' : null)).filter(Boolean));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\\n') + '\\n'], {type: 'text/csv'}));
  a.download = 'review_decisions.csv'; a.click();
}
document.addEventListener('keydown', e => {
  if (e.key === 'y') set('yes'); else if (e.key === 'n') set('no'); else if (e.key === 's') set('scene');
  else if (e.key === 'u') set('unsure'); else if (e.key === 'ArrowLeft') go(-1); else if (e.key === 'ArrowRight') go(1);
});
const j0 = PAIRS.findIndex(open); i = j0 >= 0 ? j0 : 0; show();
"""


def write_review_html(work: Path, queue: pd.DataFrame) -> None:
    def rel(p):
        return os.path.relpath(Path(p).resolve(), work.resolve())

    def dims(p):
        with Image.open(p) as im:
            return f"{im.width}×{im.height}"

    data = [{"id": r.pair_id, "a": rel(r.a_path), "b": rel(r.b_path), "ad": dims(r.a_path), "bd": dims(r.b_path),
             "ga": int(r.ga), "gb": int(r.gb), "audit": bool(r.audit), "rank": int(getattr(r, "rank", 0))}
            for r in queue.itertuples()]
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Psoriasis-C review</title>
<style>body{{font-family:system-ui;margin:16px;background:#fff;color:#111}}
.row{{display:flex;gap:16px;align-items:flex-start;flex-wrap:wrap}} img{{max-height:420px;max-width:46vw;border:1px solid #ccc}}
button{{font-size:15px;padding:6px 12px;margin:4px}} .q{{font-size:18px;font-weight:600;margin:12px 0}} li{{margin:2px 0}}</style></head><body>
<div class="q">Is this the same photograph (possibly resized, rotated, flipped, cropped or recoloured)?</div>
<ul><li><b>y</b> — yes, the same photograph</li>
<li><b>s</b> — no, but the same scene/person photographed again (both kept, same split)</li>
<li><b>n</b> — no, different</li><li><b>u</b> — unsure (both kept, same split)</li></ul>
<div>←/→ navigate. Decisions are kept in this browser; export when done (partial exports are fine).</div>
<div><span id="pid"></span> · <span id="prog"></span> · <i id="cur"></i></div>
<div style="font-weight:600;margin:6px 0;color:#0a5" id="stop"></div>
<div><button onclick="set('yes')">Same photo (y)</button><button onclick="set('scene')">Same scene (s)</button><button onclick="set('no')">Different (n)</button><button onclick="set('unsure')">Unsure (u)</button>
<button onclick="go(-1)">←</button><button onclick="go(1)">→</button>
<button onclick="nextOpen()">Next undecided</button><button onclick="exportCsv()">Export review_decisions.csv</button></div>
<div class="row"><figure><img id="a"><figcaption id="ad"></figcaption></figure>
<figure><img id="b"><figcaption id="bd"></figcaption></figure></div>
<script>const PAIRS = {json.dumps(data)};{REVIEW_JS}</script></body></html>"""
    (work / "review.html").write_text(html)


# ----------------------------------------------------------------------- build

def read_csv_opt(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def cmd_build(args):
    work, dest = args.work, args.dest
    files = pd.read_csv(work / "files.csv")
    items = pd.read_csv(work / "items.csv")
    pairs = pd.read_csv(work / "pairs.csv", keep_default_na=False)
    leak = read_csv_opt(work / "leak_pairs.csv")
    if leak is not None and len(leak):
        if "round" not in leak:
            leak["round"] = 1
        # Pairs of the post-split round were flagged on the final split; they are applied
        # after splitting (removals only), so the split is not redrawn.
        kind = np.where(leak["round"] == args.post_split_round, "leak_final", "leak")
        pairs = pd.concat([pairs, leak.assign(kind=kind, audit=False)[["a", "b", "kind", "pair_id", "audit"]]],
                          ignore_index=True)
    pairs["a"], pairs["b"] = pairs["a"].astype(int), pairs["b"].astype(int)
    n = len(items)

    dec = read_csv_opt(work / "review_decisions.csv")
    dmap = dict(zip(dec["pair_id"], dec["decision"])) if dec is not None else {}
    pairs["decision"] = pairs["pair_id"].map(lambda p: dmap.get(p, "") if p else "")

    # Edges: automatic (dHash) pairs, unless the audit said "no"/"unsure" (then the pair
    # is only linked: both kept, same split). Candidate pairs are always linked.
    # All decisions are applied to the pooled images BEFORE the single split:
    # - automatic (dHash) pairs group, unless the audit said no/unsure/scene (then linked);
    # - leak-test pairs judged the same photograph ("yes", or "implied" by other yes
    #   answers) group; "unsure" and "scene" link; "no" adds nothing;
    # - candidate pairs verified by keypoints link.
    leak = pairs["kind"] == "leak"
    audited_not_yes = (pairs["kind"] == "auto") & pairs["decision"].isin(["no", "unsure", "scene"])
    is_auto = (pairs["kind"] == "auto") & ~audited_not_yes
    leak_yes = leak & pairs["decision"].isin(["yes", "implied"])
    must_link = ((pairs["kind"] == "linked") | audited_not_yes
                 | (leak & pairs["decision"].isin(["unsure", "scene"])))
    dsu = DSU(n)
    src = {}  # item -> strongest decision source touching it
    for r in pairs[is_auto].itertuples():
        dsu.union(r.a, r.b)
        src[r.a] = src[r.b] = "auto"
    for r in pairs[leak_yes].itertuples():
        dsu.union(r.a, r.b)
        src[r.a] = src[r.b] = "manual"
    items["group"] = [dsu.find(i) for i in range(n)]

    # Representative per group: highest resolution, then larger file, then path.
    items["px"] = items["w"] * items["h"]
    order = items.sort_values(["group", "px", "nbytes", "path"], ascending=[True, False, False, True])
    rep = order.groupby("group")["item"].first()
    glabels = items.groupby("group")["labels"].agg(lambda s: sorted(set(";".join(s).split(";"))))
    gmd5 = items.groupby("group")["md5"].agg(list)

    # Label conflicts: the same photograph under different labels cannot be resolved
    # without an expert, so the whole group is dropped.
    conflicts, glabel, gstatus = [], {}, {}
    for g, labs in glabels.items():
        if len(labs) == 1:
            glabel[g], gstatus[g] = labs[0], "ok"
        else:
            conflicts.append(g)
            gstatus[g] = "label_conflict"

    kept_groups = [g for g in rep.index if g in glabel]

    # Must-link components for the split.
    ml = DSU(n)
    for r in pairs[must_link].itertuples():
        ml.union(dsu.find(r.a), dsu.find(r.b))
    # Optional (--leak-links, off by default): also link every pair above a leak-detector
    # match threshold unless reviewed as different. Not used for Psoriasis-C: the large
    # same-patient blocks it creates skew the stratified split.
    n_leak_links = 0
    if args.leak_links:
        reviewed_no = {(min(r.a, r.b), max(r.a, r.b)) for r in pairs[(pairs["kind"] == "leak") & (pairs["decision"] == "no")].itertuples()}
        doctor = scan(args.source, ("test2",))
        pos = pd.read_csv(work / "positives.csv")
        for m in LEAK_METHODS:
            f = {s_: features(m, s_, items, doctor, pos, work, False) for s_ in ("paper", "doctor", "pos")}
            thr = calibrate(m, f["paper"], f["doctor"], f["pos"], pos)["auto_if_score_gt"]
            S = similarity(m, f["paper"], f["paper"])
            ia, ib = np.where(np.triu(S > thr, 1))
            for x, y in zip(ia, ib):
                if (int(x), int(y)) in reviewed_no:
                    continue
                gx, gy = dsu.find(int(x)), dsu.find(int(y))
                if ml.find(gx) != ml.find(gy):
                    ml.union(gx, gy)
                    n_leak_links += 1
    reps = pd.DataFrame({"group": kept_groups})
    reps["item"] = reps["group"].map(rep)
    reps["label"] = reps["group"].map(glabel)
    reps["split_unit"] = [ml.find(g) for g in reps["group"]]

    from sklearn.model_selection import StratifiedGroupKFold

    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    fold = np.empty(len(reps), int)
    for k, (_, te) in enumerate(sgkf.split(reps, reps["label"], reps["split_unit"])):
        fold[te] = k
    reps["new_split"] = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))

    drop_groups = {}
    # Post-split check: pairs flagged on the final split. Confirmed copies ("yes",
    # "implied") keep only the image in the earliest split (train < val < test); for
    # "unsure" pairs in different splits the image in the later split is removed.
    # "scene" / "no" keep both. The split itself is not redrawn.
    fin = pairs[pairs["kind"] == "leak_final"]
    n_post_removed = 0
    if len(fin):
        rank = {"train": 0, "val": 1, "test": 2}
        rep_split = dict(zip(reps["group"], reps["new_split"]))
        rep_path_of = items.set_index("item")["path"]
        same = DSU(n)
        for r in fin[fin["decision"].isin(["yes", "implied"])].itertuples():
            ga, gb = dsu.find(r.a), dsu.find(r.b)
            if ga in rep_split and gb in rep_split:
                same.union(ga, gb)
        comps = {}
        for g in rep_split:
            comps.setdefault(same.find(g), []).append(g)
        for members in comps.values():
            if len(members) > 1:
                keep = min(members, key=lambda g: (rank[rep_split[g]], g))
                for g in members:
                    if g != keep:
                        drop_groups[g] = f"same photograph as {rep_path_of[rep[keep]]} (check on final split)"
        for r in fin[fin["decision"] == "unsure"].itertuples():
            ga, gb = dsu.find(r.a), dsu.find(r.b)
            if ga in rep_split and gb in rep_split and ga not in drop_groups and gb not in drop_groups \
                    and rep_split[ga] != rep_split[gb]:
                hi = ga if rank[rep_split[ga]] > rank[rep_split[gb]] else gb
                drop_groups[hi] = "unsure pair across splits (check on final split)"
        for g in drop_groups:
            src[rep[g]] = "manual"
        n_post_removed = len(drop_groups)
        reps = reps[~reps["group"].isin(drop_groups)].reset_index(drop=True)

    # Copy and manifest.
    if dest.exists():
        if not args.force:
            raise FileExistsError(f"{dest} exists; pass --force to rebuild it.")
        shutil.rmtree(dest)
    rep_info = reps.set_index("item")
    item_group = items.set_index("item")["group"]
    rep_path = items.set_index("item")["path"]
    out_rows, kept_file = [], {}
    for r in rep_info.itertuples():
        src_path = Path(rep_path[r.Index])
        d = dest / r.new_split / PRETTY[r.label]
        d.mkdir(parents=True, exist_ok=True)
        target = d / src_path.name
        k = 2
        while target.exists():
            target = d / f"{src_path.stem}_{k}{src_path.suffix}"
            k += 1
        shutil.copy2(src_path, target)
        kept_file[r.Index] = str(target)

    group_rep_path = {g: rep_path[i] for g, i in rep.items()}
    for f in files.itertuples():
        g = item_group[f.item]
        row = {"path": f.path, "orig_split": f.split, "orig_label": f.label, "md5": f.md5,
               "item": f.item, "group": int(g), "kept": False, "new_path": "", "new_split": "",
               "new_label": "", "decision_source": "", "drop_reason": ""}
        is_item_rep_file = f.path == rep_path[f.item]
        if f.item in kept_file and is_item_rep_file:
            row.update(kept=True, new_path=kept_file[f.item], new_split=rep_info.at[f.item, "new_split"],
                       new_label=rep_info.at[f.item, "label"],
                       decision_source="")
        elif g in drop_groups:
            row.update(decision_source="manual", drop_reason=drop_groups[g])
        elif gstatus[g] == "label_conflict":
            row.update(decision_source="label_conflict",
                       drop_reason=f"same photograph with conflicting labels: {'/'.join(glabels[g])}")
        elif not is_item_rep_file:
            row.update(decision_source="md5", drop_reason=f"byte-identical to {rep_path[f.item]}")
        else:
            row.update(decision_source=src.get(f.item, ""), drop_reason=f"same photograph as {group_rep_path[g]}")
        out_rows.append(row)
    manifest = pd.DataFrame(out_rows)
    manifest.to_csv(dest / "manifest.csv", index=False)

    counts = pd.crosstab(reps["label"], reps["new_split"]).reindex(columns=list(SPLITS), fill_value=0)
    counts["total"] = counts.sum(axis=1)
    n_queue = int((pairs["pair_id"] != "").sum())
    summary = {
        "audit_complete": bool(all(p in dmap for p in pairs.loc[(pairs["kind"] != "leak") & (pairs["pair_id"] != ""), "pair_id"])),
        "leak_review_complete": bool(all(d != "" for d in pairs.loc[pairs["kind"] == "leak", "decision"])),
        "linked_pairs_same_split": int((pairs["kind"] == "linked").sum()),
        "leak_detector_links_added": n_leak_links,
        "post_split_check": {"pairs": int(len(fin)), "decided": int((fin["decision"] != "").sum()),
                             "images_removed": n_post_removed},
        "leak_test_pairs": pairs.loc[pairs["kind"] == "leak", "decision"].replace("", "undecided").value_counts().to_dict(),
        "audit": audit_stats(pairs),
        "label_conflict_groups_dropped": len(conflicts),
        "files_in": len(files), "images_kept": len(reps),
        "dropped": manifest.loc[~manifest["kept"], "decision_source"].replace("", "pending").value_counts().to_dict(),
        "counts": counts.to_dict(orient="index"),
    }
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    print(counts.to_string())
    print(json.dumps({k: v for k, v in summary.items() if k != "counts"}, indent=2))


def audit_stats(pairs: pd.DataFrame) -> dict:
    a = pairs[(pairs["audit"].astype(str) == "True") & (pairs["decision"] != "")]
    yes = int((a["decision"] == "yes").sum())
    return {"decided": len(a), "confirmed_yes": yes, "precision": (yes / len(a)) if len(a) else None}


# -------------------------------------------------------------------- leaktest

def cmd_leaktest(args):
    work, dest = args.work, args.dest
    items = pd.read_csv(work / "items.csv")
    pos = pd.read_csv(work / "positives.csv")
    doctor = scan(args.source, ("test2",))
    man = pd.read_csv(dest / "manifest.csv", keep_default_na=False)
    kept = man[man["kept"].astype(str) == "True"]
    test = kept.loc[kept["new_split"] == "test", "item"].to_numpy()
    other = kept.loc[kept["new_split"] != "test", "item"].to_numpy()
    report, flagged = {}, []
    for m in LEAK_METHODS:
        try:
            f = {s: features(m, s, items, doctor, pos, work, args.allow_download) for s in ("paper", "doctor", "pos")}
        except RuntimeError as e:
            report[m] = {"skipped": str(e)}
            continue
        cal = calibrate(m, f["paper"], f["doctor"], f["pos"], pos)
        S = similarity(m, f["paper"][test], f["paper"][other])
        # Flag pairs more similar than EVERY known-different pair (match threshold).
        hit = np.argwhere(S > cal["auto_if_score_gt"])
        for i, j in hit:
            flagged.append({"method": m, "score": float(S[i, j]),
                            "test_path": items.at[test[i], "path"], "trainval_path": items.at[other[j], "path"]})
        report[m] = {"calibration": cal, "test_vs_trainval_pairs": int(S.size), "flagged_pairs": int(len(hit))}
    pd.DataFrame(flagged, columns=["method", "score", "test_path", "trainval_path"]).to_csv(
        dest / "leaktest_flagged.csv", index=False)
    (dest / "leaktest.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({m: {k: v for k, v in r.items() if k != "calibration"} for m, r in report.items()}, indent=2))
    if args.link:
        n_new = add_leak_pairs(work, items, flagged)
        print(f"leak pairs added for linking/review: {n_new}")


def add_leak_pairs(work: Path, items: pd.DataFrame, flagged: list) -> int:
    """Append flagged cross-split pairs to leak_pairs.csv and refresh review.html."""
    idx = {p: i for i, p in enumerate(items["path"])}
    path = work / "leak_pairs.csv"
    old = read_csv_opt(path)
    old = old if old is not None else pd.DataFrame(columns=["pair_id", "a", "b", "method", "score"])
    seen = {(min(a, b), max(a, b)) for a, b in zip(old["a"], old["b"])}
    rows = []
    for fl in flagged:
        a, b = idx[fl["test_path"]], idx[fl["trainval_path"]]
        k = (min(a, b), max(a, b))
        if k in seen:
            continue
        seen.add(k)
        rows.append({"a": k[0], "b": k[1], "method": fl["method"], "score": fl["score"]})
    start = len(old)
    new = pd.DataFrame(rows, columns=["a", "b", "method", "score"])
    new.insert(0, "pair_id", [f"L{start + i + 1:05d}" for i in range(len(new))])
    new["round"] = int(old["round"].max()) + 1 if "round" in old and len(old) else 1
    allp = pd.concat([old, new], ignore_index=True)
    allp.to_csv(path, index=False)

    pairs = pd.read_csv(work / "pairs.csv", keep_default_na=False)
    d = DSU(len(items))
    for a, b in zip(pairs.loc[pairs["kind"] == "auto", "a"], pairs.loc[pairs["kind"] == "auto", "b"]):
        d.union(int(a), int(b))
    audit = pairs[pairs["pair_id"] != ""][["pair_id", "a_path", "b_path", "ga", "gb", "audit"]]
    lk = allp.assign(a_path=items.loc[allp["a"].astype(int), "path"].to_numpy(),
                     b_path=items.loc[allp["b"].astype(int), "path"].to_numpy(),
                     ga=[d.find(int(x)) for x in allp["a"]], gb=[d.find(int(x)) for x in allp["b"]], audit=False)
    queue = pd.concat([audit, lk[audit.columns]], ignore_index=True).sample(frac=1, random_state=SEED)
    queue["audit"] = queue["audit"].astype(str) == "True"

    # Pairs flagged on the current split and not yet decided are reviewed in rank order
    # (pHash flags first, then EfficientNet by similarity), with the stopping rule of
    # Groger et al. (2023): stop after 58 consecutive "different" answers.
    dec = read_csv_opt(work / "review_decisions.csv")
    decided = set(dec["pair_id"]) if dec is not None else set()
    key_to_id = {(int(a), int(b)): pid for pid, a, b in zip(allp["pair_id"], allp["a"], allp["b"])}
    ranked = []
    for fl in flagged:
        a, b = idx[fl["test_path"]], idx[fl["trainval_path"]]
        pid = key_to_id[(min(a, b), max(a, b))]
        if pid not in decided:
            ranked.append((0 if fl["method"] == "phash" else 1, -fl["score"], pid))
    order = []
    for _, _, pid in sorted(ranked):
        if pid not in order:
            order.append(pid)
    rank = {pid: k + 1 for k, pid in enumerate(order)}
    queue["rank"] = queue["pair_id"].map(rank).fillna(0).astype(int)
    # Undecided pairs that are not flagged on the current split are left off the page.
    stale = (queue["rank"] == 0) & ~queue["pair_id"].isin(decided)
    queue = pd.concat([queue[queue["rank"] > 0].sort_values("rank"), queue[(queue["rank"] == 0) & ~stale]])
    write_review_html(work, queue)
    return len(new)


# ------------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["detect", "build", "leaktest"])
    ap.add_argument("--source", type=Path, default=Path("./Psoriasis"))
    ap.add_argument("--work", type=Path, default=Path("./Psoriasis-C_work"))
    ap.add_argument("--dest", type=Path, default=Path("./Psoriasis-C"))
    ap.add_argument("--force", action="store_true", help="build: replace an existing dest")
    ap.add_argument("--allow-download", action="store_true", help="leaktest: fetch missing ImageNet weights")
    ap.add_argument("--leak-links", action="store_true",
                    help="build: also link every pair above the leak-detector thresholds (off by default)")
    ap.add_argument("--post-split-round", type=int, default=3,
                    help="build: leak-pair round flagged on the final split, applied after splitting")
    ap.add_argument("--link", action="store_true",
                    help="leaktest: link flagged pairs (same split) and add them to review.html")
    args = ap.parse_args()
    {"detect": cmd_detect, "build": cmd_build, "leaktest": cmd_leaktest}[args.command](args)


if __name__ == "__main__":
    main()
