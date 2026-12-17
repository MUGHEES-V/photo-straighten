"""Print the README's tables and the pass marks from results/heldout.json, so that no figure is typed by hand.

    python tools/tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"do_nothing": "Do nothing (answer 0)", "lines": "Line directions, no training", "cnn": "ResNet-18",
         "vit_quarter": "DINOv2 ViT-S, quarter of the photos", "vit_half": "DINOv2 ViT-S, half of the photos", "vit": "DINOv2 ViT-S, all photos"}
ORDER = ["do_nothing", "lines", "cnn", "vit_quarter", "vit_half", "vit"]
TURNED = [("same_source", "Places test photos turned by a random angle"), ("york_turned", "York photos turned by a random angle"),
          ("sun_turned", "SUN RGB-D photos turned by a random angle")]


def get(r, s, m):
    return r["sets"][s]["methods"][m]


def evaluate(r: dict) -> list[tuple[str, bool, str]]:
    g = lambda s, m, k: get(r, s, m)[k]
    ok = []
    ok.append(("1 same-source error at most 1.0 degree", g("same_source", "vit", "mae") <= 1.0, f"{g('same_source', 'vit', 'mae'):.2f}"))
    ok.append(("2 different-source error at most 2.0 degrees", g("york_turned", "vit", "mae") <= 2.0 and g("sun_turned", "vit", "mae") <= 2.0,
               f"York {g('york_turned', 'vit', 'mae'):.2f}, SUN RGB-D {g('sun_turned', 'vit', 'mae'):.2f}"))
    ok.append(("3 network beats line baseline on all three", all(g(s, "vit", "mae") < g(s, "lines", "mae") for s, _ in TURNED),
               ", ".join(f"{g(s, 'vit', 'mae'):.2f} against {g(s, 'lines', 'mae'):.2f}" for s, _ in TURNED)))
    ok.append(("4 transformer beats CNN on all three", all(g(s, "vit", "mae") < g(s, "cnn", "mae") for s, _ in TURNED),
               ", ".join(f"{g(s, 'vit', 'mae'):.2f} against {g(s, 'cnn', 'mae'):.2f}" for s, _ in TURNED)))
    ok.append(("5 shares within 1 and 5 degrees", g("same_source", "vit", "within1") >= 0.6 and g("same_source", "vit", "within5") >= 0.95
               and g("york_turned", "vit", "within5") >= 0.9 and g("sun_turned", "vit", "within5") >= 0.9,
               f"same source {100 * g('same_source', 'vit', 'within1'):.1f}% and {100 * g('same_source', 'vit', 'within5'):.1f}%; within 5: York {100 * g('york_turned', 'vit', 'within5'):.1f}%, SUN RGB-D {100 * g('sun_turned', 'vit', 'within5'):.1f}%"))
    level = all(np.median(np.abs(get(r, s, "vit")["pred"])) <= 0.5 and g(s, "vit", "within1") >= 0.8 for s in ("york_level", "sun_level"))
    better = g("york_natural", "vit", "mae") < g("york_natural", "do_nothing", "mae")
    ok.append(("6 level photos left alone, and better than doing nothing on York as it is", level and better,
               f"median answer York {np.median(np.abs(get(r, 'york_level', 'vit')['pred'])):.2f}, SUN RGB-D {np.median(np.abs(get(r, 'sun_level', 'vit')['pred'])):.2f}; York as it is {g('york_natural', 'vit', 'mae'):.2f} against {g('york_natural', 'do_nothing', 'mae'):.2f}"))
    ok.append(("7 not reading artefacts", abs(g("noise", "vit", "correlation_with_angle")) < 0.15 and g("path_switch", "vit", "mean_abs_change_between_paths") <= 0.5,
               f"correlation {g('noise', 'vit', 'correlation_with_angle'):+.3f}, change {g('path_switch', 'vit', 'mean_abs_change_between_paths'):.2f}"))
    scaled = all(g(s, "vit", "mae") <= 0.9 * g(s, "vit_quarter", "mae") and min(g(s, "vit", "mae"), g(s, "vit_quarter", "mae")) <= g(s, "vit_half", "mae") <= max(g(s, "vit", "mae"), g(s, "vit_quarter", "mae")) for s, _ in TURNED)
    ok.append(("8 more photos help (10 per cent, half in between)", scaled, ", ".join(f"{g(s, 'vit_quarter', 'mae'):.2f} / {g(s, 'vit_half', 'mae'):.2f} / {g(s, 'vit', 'mae'):.2f}" for s, _ in TURNED)))
    onnx = r.get("onnx", {}).get("vit", {})
    ok.append(("9 speed and agreement", bool(onnx) and onnx["median_seconds_one_photo"] <= 0.25 and onnx["max_difference_from_torch"] <= 1e-3,
               f"{onnx.get('median_seconds_one_photo', float('nan')):.3f} s, difference {onnx.get('max_difference_from_torch', float('nan')):.1e}"))
    return ok


def main() -> int:
    r = json.loads((ROOT / "results" / "heldout.json").read_text(encoding="utf-8"))
    for s, title in TURNED:
        n = r["sets"][s]["methods"]["vit"]["n"]
        print(f"\n{title} (n = {n})\n\n| Method | Mean error | Median error | Within 1 degree | Within 5 degrees |\n|---|---|---|---|---|")
        for m in ORDER:
            v = get(r, s, m)
            print(f"| {NAMES[m]} | {v['mae']:.2f} | {v['median']:.2f} | {100 * v['within1']:.1f}% | {100 * v['within5']:.1f}% |")
    print("\nPhotos as they are, and photos made level by measurement (n in brackets). Mean error in degrees\n\n| Method | " + " | ".join(f"{s.replace('_', ' ')} ({r['sets'][s]['methods']['vit']['n']})" for s in ("york_natural", "york_level", "sun_natural", "sun_level")) + " |\n|---|---|---|---|---|")
    for m in ORDER:
        print(f"| {NAMES[m]} | " + " | ".join(f"{get(r, s, m)['mae']:.2f}" for s in ("york_natural", "york_level", "sun_natural", "sun_level")) + " |")
    print("\nWhether the answer follows the artefacts of turning\n\n| Method | Noise: correlation of answer with angle | Noise: mean absolute answer | Level photos: change between two paths |\n|---|---|---|---|")
    for m in ORDER[1:]:
        print(f"| {NAMES[m]} | {get(r, 'noise', m)['correlation_with_angle']:+.3f} | {get(r, 'noise', m)['mean_abs_answer']:.2f} | {get(r, 'path_switch', m)['mean_abs_change_between_paths']:.2f} |")
    print("\n| Model | File size | Median time for one photo on the processor | Difference from PyTorch |\n|---|---|---|---|")
    for m, v in sorted(r.get("onnx", {}).items()):
        print(f"| {NAMES.get(m, m)} | {v['bytes'] / 1e6:.1f} MB | {1000 * v['median_seconds_one_photo']:.0f} ms | {v['max_difference_from_torch']:.1e} |")
    print()
    for name, ok, detail in evaluate(r):
        print(f"mark {name}: {'met' if ok else 'MISSED'} ({detail})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
