"""Downscale the doctor photos to the resolution of the training images.

Psoriasis-C training images have a median long side of 720 px, while the doctor
photos are mostly 4608x3456. This writes a copy of Psoriasis/test2 with each photo
resized to a 720 px long side (Lanczos) and re-saved as JPEG (quality 85), keeping
the class folders. Pixels keep their stored orientation, as the training pipeline
reads them, so the only change is resolution and compression.

    python -m scripts.make_doctor_downscaled
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=Path("./Psoriasis/test2"))
    ap.add_argument("--dest", type=Path, default=Path("./Psoriasis-doctor-downscaled/test2"))
    ap.add_argument("--long-side", type=int, default=720)
    ap.add_argument("--quality", type=int, default=85)
    args = ap.parse_args()

    if args.dest.exists() and any(args.dest.rglob("*")):
        raise FileExistsError(f"{args.dest} already exists and is not empty.")
    n = 0
    for src in sorted(args.source.rglob("*")):
        if not (src.is_file() and src.suffix.lower() in IMAGE_EXTS):
            continue
        out = args.dest / src.relative_to(args.source)
        out = out.with_suffix(".jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail((args.long_side, args.long_side), Image.LANCZOS)
            im.save(out, "JPEG", quality=args.quality)
        n += 1
    print(f"Wrote {n} images to {args.dest}")


if __name__ == "__main__":
    main()
