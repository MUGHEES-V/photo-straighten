"""The held-out run.

    python tools/evaluate.py --cache CACHE --models RUN_DIR --york RAW/YorkUrbanDB --sun RAW/sun-test-1.parquet RAW/sun-test-2.parquet

Run once, after tools/tune.py wrote results/tuning.json and the settings were committed. Writes results/heldout.json
and refuses to run again while that file exists. `--part tune` is a rehearsal on the tuning side (Places photos of
the tune split, SUN RGB-D training shard): it writes results/rehearsal.json and may be repeated.

Sets (every picture goes through the same `view` path, level ones included):
  same_source     Places photos of the test split, one random angle each, uniform in -25..25
  york_natural    the York photos as they are; true tilt from the database's own vanishing points
  york_turned     each York photo turned by 4 random angles in -20..20; true tilt is the angle plus the photo's own
  york_level      each York photo turned by minus its own tilt, so that it is level by the database's measurement
  sun_*           the same three for SUN RGB-D Kinect v1 photos, with the tilt from the camera's gravity direction
  noise           pictures of random texture, turned by random angles: the answer should not follow the angle
  path_switch     test photos, level, through the usual path and through a plain crop with no warp and no JPEG
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import cv2
import numpy as np

import _data
import _metrics
import _models
import _sets
from straighten.view import CANVAS, SIZE, view

ROOT = Path(__file__).resolve().parent.parent
N_SAME, N_NOISE, N_PATH = 2000, 300, 300


def noise_canvases(n: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        f = rng.normal(size=(CANVAS, CANVAS, 3)).astype(np.float32)
        s = float(rng.choice([0.0, 1.0, 2.0, 4.0]))
        if s:
            f = cv2.GaussianBlur(f, (0, 0), s)
        f = (f - f.mean()) / (f.std() + 1e-6)
        out.append(np.clip(128 + 50 * f, 0, 255).astype(np.uint8))
    return out


def plain_crop(canvas: np.ndarray) -> np.ndarray:
    """A level picture by another route: cut the middle and shrink it, with no warp and no JPEG."""
    m = round((CANVAS - 198) / 2)
    return cv2.resize(canvas[m:CANVAS - m, m:CANVAS - m], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def build(sets: dict, name: str, canvases, angles, truth, seed: int) -> None:
    sets[name] = {"views": _data.make_views(canvases, np.asarray(angles), seed), "truth": np.asarray(truth, dtype=np.float64)}


def different_source(sets: dict, prefix: str, items: list[dict], seed: int) -> None:
    c = [i["canvas"] for i in items]
    r = np.array([i["tilt"] for i in items])
    build(sets, f"{prefix}_natural", c, np.zeros(len(c)), r, seed)
    rng = np.random.default_rng(seed + 1)
    k = 4 if prefix == "york" else 1
    reps = [(canvas, rr) for canvas, rr in zip(c, r) for _ in range(k)]
    a = rng.uniform(-20, 20, len(reps))
    build(sets, f"{prefix}_turned", [x[0] for x in reps], a, a + np.array([x[1] for x in reps]), seed + 2)
    build(sets, f"{prefix}_level", c, -r, np.zeros(len(c)), seed + 3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--york", help="the York Urban DB folder (not in the rehearsal)")
    ap.add_argument("--sun", nargs="+", required=True, help="SUN RGB-D parquet files")
    ap.add_argument("--part", choices=("test", "tune"), default="test")
    args = ap.parse_args()
    out = ROOT / "results" / ("heldout.json" if args.part == "test" else "rehearsal.json")
    if args.part == "test" and out.exists():
        print(f"{out} exists: the held-out run has been made")
        return 1
    tuning = json.loads((ROOT / "results" / "tuning.json").read_text())
    cache = _data.Cache(args.cache)
    photos = cache.indices(args.part)
    sets: dict = {}
    n = min(N_SAME, len(photos))
    a = _data.tilt_angles(n, seed=11)
    canvases = [cache.canvas(int(i)) for i in photos[:n]]
    build(sets, "same_source", canvases, a, a, 12)
    different_source(sets, "sun", _sets.sun(args.sun), 30)
    if args.part == "test":
        different_source(sets, "york", _sets.york(args.york, ROOT / "results" / "york_roll.json"), 40)
    rng = np.random.default_rng(50)
    an = rng.uniform(-25, 25, N_NOISE)
    build(sets, "noise", noise_canvases(N_NOISE, 51), an, an, 52)
    sets["path_switch"] = {"views": np.stack([view(c, 0.0, np.random.default_rng(i), 85) for i, c in enumerate(canvases[:N_PATH])]),
                           "plain": np.stack([plain_crop(c) for c in canvases[:N_PATH]]), "truth": np.zeros(N_PATH)}

    methods: dict[str, callable] = {"do_nothing": _models.zero, "lines": lambda v: _models.lines(v, tuning["chosen_lines"])}
    for onnx in sorted(Path(args.models).glob("*.onnx")):
        s = _models.onnx_session(onnx)
        w = tuning["networks"][onnx.stem]["chosen_window"]
        methods[onnx.stem] = (lambda s, w: lambda v: _models.network(s, v, w))(s, w)

    result = {"part": args.part, "processor": platform.processor(), "tuning_file": "results/tuning.json", "sets": {}}
    for name, s in sets.items():
        entry = {"truth": [round(float(x), 3) for x in s["truth"]], "methods": {}}
        for m, f in methods.items():
            pred = np.asarray(f(s["views"]), dtype=np.float64)
            e = {"pred": [round(float(x), 3) for x in pred], **_metrics.summary(pred, s["truth"])}
            if name == "noise":
                e["correlation_with_angle"] = float(np.corrcoef(pred, s["truth"])[0, 1]) if pred.std() > 0 else 0.0
                e["mean_abs_answer"] = float(np.abs(pred).mean())
            if name == "path_switch":
                other = np.asarray(f(s["plain"]), dtype=np.float64)
                e["mean_abs_change_between_paths"] = float(np.abs(pred - other).mean())
                e["mean_abs_answer_plain_path"] = float(np.abs(other).mean())
            entry["methods"][m] = e
        result["sets"][name] = entry
        print(name, {m: round(v["mae"], 2) for m, v in entry["methods"].items()}, flush=True)
    for info in Path(args.models).glob("*.json"):
        result.setdefault("onnx", {})[info.stem] = json.loads(info.read_text())
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
