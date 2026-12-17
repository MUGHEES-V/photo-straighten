"""The tilt of each York Urban DB photo, from the database's own ground truth, and a check of it.

    python tools/york_roll.py --york RAW/YorkUrbanDB --out results/york_roll.json

The database gives, for each photo, the three Manhattan directions of the scene as unit vectors in the camera
frame (`GroundTruthVP_Orthogonal_CamParams.mat`, columns, the second being the vertical one) and the hand-labelled
line segments with the vanishing point each belongs to (`LinesAndVP.mat`).

The tilt used here is the direction of the scene's vertical at the centre of the picture: a vertical direction with
camera coordinates (x left, y down, z forward) is drawn at the centre of the picture along (-x, y). A photo that is
level has x = 0. The sign convention is that of straighten/bins.py: positive means turned anticlockwise on the display.

Check: the same direction is found a second way, from the labelled vertical segments alone (the point where they
meet, as a least-squares estimate), and the two are compared.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import scipy.io as sio


def tilt_of_direction(dx: float, dy: float) -> float:
    """Tilt in degrees of a vertical whose image direction is (dx, dy), x to the right and y down, either sign."""
    if dy > 0:
        dx, dy = -dx, -dy                        # make it point up
    return math.degrees(math.atan2(-dx, -dy))


def tilt_from_vp_vector(v: np.ndarray) -> float:
    """The tilt at the picture's centre from the unit vector of the vertical direction in the camera frame.

    The database's camera frame has x pointing to the left of the picture (found by comparing with the labelled
    segments: with x to the right the two estimates correlate at -0.91, with x flipped they agree)."""
    return tilt_of_direction(-float(v[0]), float(v[1]))


def tilt_from_segments(segments: np.ndarray, centre: tuple[float, float]) -> float | None:
    """The tilt at the centre from labelled vertical segments, shape (n, 4) as x1 y1 x2 y2.

    Each segment is a line a x + b y = c. The point nearest to all of them (least squares, lines weighted by their
    length) is the vanishing point; the direction from the centre to it is the vertical at the centre.
    """
    if len(segments) < 2:
        return None
    d = segments[:, 2:] - segments[:, :2]
    length = np.hypot(d[:, 0], d[:, 1])
    n = np.stack([-d[:, 1], d[:, 0]], axis=1) / length[:, None]
    c = (n * segments[:, :2]).sum(axis=1)
    w = length
    A = (n * w[:, None]).T @ n
    b = (n * (w * c)[:, None]).sum(axis=0)
    try:
        vp = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    off = vp - np.array(centre)
    if np.hypot(*off) < 1.0:
        return None
    if np.abs(off[1]) < 1e-9 and np.abs(off[0]) < 1e-9:
        return None
    if np.hypot(*off) > 1e5:                    # the verticals are parallel in the picture: the direction of the segments
        off = (d / length[:, None]).mean(axis=0)
    return tilt_of_direction(float(off[0]), float(off[1]))


def read(york: Path) -> list[dict]:
    names = [str(x[0][0]).strip("\\/") for x in sio.loadmat(york / "Manhattan_Image_DB_Names.mat")["Manhattan_Image_DB_Names"]]
    pp = sio.loadmat(york / "cameraParameters.mat")["pp"].ravel() - 1.0            # pixel coordinates from 0
    rows = []
    for name in names:
        vp = sio.loadmat(york / name / f"{name}GroundTruthVP_Orthogonal_CamParams.mat")["vp_orthogonal"]
        lv = sio.loadmat(york / name / f"{name}LinesAndVP.mat")
        assoc = lv["vp_association"].ravel()
        seg = np.hstack([lv["lines"][0::2], lv["lines"][1::2]])                    # (n, 4): x1 y1, x2 y2
        rows.append({"name": name, "tilt_from_vector": tilt_from_vp_vector(vp[:, 1]),
                     "tilt_from_segments": tilt_from_segments(seg[assoc == 2] - 1.0, tuple(pp)),
                     "vertical_segments": int((assoc == 2).sum()), "pp": [float(pp[0]), float(pp[1])]})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--york", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = read(Path(args.york))
    both = [(r["tilt_from_vector"], r["tilt_from_segments"]) for r in rows if r["tilt_from_segments"] is not None]
    diff = np.array([a - b for a, b in both])
    summary = {"photos": len(rows), "compared": len(both), "median_abs_difference_between_the_two": float(np.median(np.abs(diff))),
               "share_within_1_degree": float((np.abs(diff) <= 1).mean()), "median_abs_tilt": float(np.median([abs(r["tilt_from_vector"]) for r in rows])),
               "largest_abs_tilt": float(max(abs(r["tilt_from_vector"]) for r in rows)), "mean_tilt": float(np.mean([r["tilt_from_vector"] for r in rows]))}
    print(json.dumps(summary, indent=1))
    Path(args.out).write_text(json.dumps({"summary": summary, "photos": rows}, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
