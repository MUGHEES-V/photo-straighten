"""After the first held-out run: is the network reading the 8 x 8 block grid of the source photos?

    python tools/diagnose.py --cache CACHE --models RUN_DIR --out results/diagnosis.json

Only photos of the tune split are used. The Places photos are 256 px JPEG files, so their block grid is turned
with the picture when a picture is turned, and the grid then tells the angle. A photo from another source has
no such grid. The photos are read as they are, and with the grid weakened in two ways:
  - `soft`: Gaussian blur of the source photo (sigma 0.9 px). This alone does not move the grid.
  - `resized`: the source shrunk to 75% by averaging and enlarged again with a smooth filter, which moves the
    grid to another spacing and smooths it.
  - `jpeg_again`: re-compressed at quality 40 at the same size, which makes the grid stronger.
If the answers get much worse with `resized` but not with `soft`, the network depends on the grid.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import _data
import _metrics
import _models
from straighten.bins import decode


def soft(rgb):
    return cv2.GaussianBlur(rgb, (0, 0), 0.9)


def resized(rgb):
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (round(w * 0.75), round(h * 0.75)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def jpeg_again(rgb):
    ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 40])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]


TREATMENTS = {"as_they_are": lambda r: r, "soft": soft, "resized": resized, "jpeg_again": jpeg_again}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--photos", type=int, default=600)
    args = ap.parse_args()
    cache = _data.Cache(args.cache)
    photos = cache.indices("tune")[: args.photos]
    angles = _data.tilt_angles(len(photos), seed=61)
    sessions = {p.stem: _models.onnx_session(p) for p in sorted(Path(args.models).glob("*.onnx"))}
    from straighten.view import to_canvas
    result = {}
    for name, f in TREATMENTS.items():
        views = _data.make_views([to_canvas(np.ascontiguousarray(f(cache.rgb(int(i))))) for i in photos], angles, seed=62)
        result[name] = {m: _metrics.summary(decode(_models.logits(s, views), None if m != "cnn" else 2), angles) for m, s in sessions.items()}
        print(name, {m: round(v["mae"], 2) for m, v in result[name].items()}, flush=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
