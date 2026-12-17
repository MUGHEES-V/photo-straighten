"""Make the pictures in media/: credited photos tilted by a known angle, read by the model, and turned level.

    python tools/demo.py --photos PHOTOS --model tilt.onnx --out media

A level photo is tilted by turning it and cutting the largest rectangle with no empty corner, which is what a tilted
photo looks like. The model then reads the tilted picture without knowing the angle.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from straighten.crop import straighten
from straighten.onnx_model import Tilt

# (file, tilt added in degrees). Chosen before the model was run on them; the pictures are sorted afterwards by how
# far the model was off: within 2.5 degrees, or not.
DEMOS = [("house-a", 9.0), ("room-d", -7.0), ("grey-a", 13.0), ("plate-a", 6.0), ("room-c", -8.0)]
GOOD = 2.5
HEIGHT = 440


def panel(rgb: np.ndarray, text: list[str]) -> np.ndarray:
    h, w = rgb.shape[:2]
    img = cv2.resize(rgb, (round(w * HEIGHT / h), HEIGHT), interpolation=cv2.INTER_AREA)
    bar = np.full((64, img.shape[1], 3), 255, np.uint8)
    for i, t in enumerate(text):
        cv2.putText(bar, t, (8, 24 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
    return np.vstack([img, bar])


def row(photo: np.ndarray, added: float, model: Tilt) -> tuple[np.ndarray, float]:
    tilted = straighten(photo, -added)                       # turning by +added: the photo now has a tilt of added
    r = model.read(tilted)
    level = straighten(tilted, r.tilt)
    cells = [panel(tilted, [f"tilted by {added:+.0f} degrees", f"read: {r.tilt:+.1f}"]),
             panel(level, ["turned level by the model", f"left over: {added - r.tilt:+.1f}"])]
    w = max(c.shape[1] for c in cells)
    cells = [cv2.copyMakeBorder(c, 0, 0, 0, w - c.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for c in cells]
    return np.hstack(cells), r.tilt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--photos", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    model = Tilt(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = {"works": [], "misses": []}
    table = {}
    others = {p.stem: Tilt(str(p)) for p in sorted(Path(args.model).parent.glob("*.onnx"))}
    for file, added in DEMOS:
        photo = cv2.imread(str(Path(args.photos) / f"{file}.jpg"))[:, :, ::-1].copy()
        small = cv2.resize(photo, (1600, round(1600 * photo.shape[0] / photo.shape[1])), interpolation=cv2.INTER_AREA)
        r, read = row(small, added, model)
        tilted = straighten(small, -added)
        table[file] = {"added": added, **{name: round(m.read(tilted).tilt, 2) for name, m in others.items()}}
        print(file, table[file], flush=True)
        rows["works" if abs(read - added) <= GOOD else "misses"].append(r)
    for name, rs in rows.items():
        if rs:
            w = max(r.shape[1] for r in rs)
            rs = [cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rs]
            cv2.imwrite(str(out / f"{name}.jpg"), np.vstack(rs)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
    import json
    (Path(args.out).parent / "results" / "demo.json").write_text(json.dumps(table, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
