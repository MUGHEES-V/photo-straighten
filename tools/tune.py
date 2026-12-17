"""Choose the settings on the tuning side only: the Places photos of the `tune` split, turned by fixed random angles.

    python tools/tune.py --cache CACHE --models RUN_DIR --out results/tuning.json

- For each network: how the bins are read (the window of bins around the most likely one).
- For the line baseline: the shortest segment counted and the weight of horizontal segments.
Nothing from York or SUN RGB-D is used here, and no test photo.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import _data
import _metrics
import _models

WINDOWS = (0, 2, 4, 8, None)
LINES = [{"min_length": a, "horizontal_weight": b} for a, b in itertools.product((0.05, 0.10, 0.15), (0.0, 0.5, 1.0))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--models", required=True, help="a folder with the .onnx files, one per name")
    ap.add_argument("--out", required=True)
    ap.add_argument("--photos", type=int, default=800)
    args = ap.parse_args()
    cache = _data.Cache(args.cache)
    photos = cache.indices("tune")[: args.photos]
    angles = _data.tilt_angles(len(photos), seed=21)
    views = _data.make_views([cache.canvas(int(i)) for i in photos], angles, seed=22)
    result = {"photos": len(photos), "networks": {}, "lines": []}
    for onnx in sorted(Path(args.models).glob("*.onnx")):
        s = _models.onnx_session(onnx)
        lg = _models.logits(s, views)
        from straighten.bins import decode
        rows = {str(w): _metrics.summary(decode(lg, w), angles) for w in WINDOWS}
        best = min(rows, key=lambda k: rows[k]["mae"])
        result["networks"][onnx.stem] = {"windows": rows, "chosen_window": None if best == "None" else int(best)}
        print(onnx.stem, {k: round(v["mae"], 3) for k, v in rows.items()}, "->", best, flush=True)
    for p in LINES:
        result["lines"].append({"params": p, **_metrics.summary(_models.lines(views, p), angles)})
        print(p, round(result["lines"][-1]["mae"], 3), flush=True)
    result["chosen_lines"] = min(result["lines"], key=lambda r: r["mae"])["params"]
    result["zero"] = _metrics.summary(np.zeros(len(angles)), angles)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
