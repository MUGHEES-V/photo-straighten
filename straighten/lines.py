"""The baseline that needs no training: where do the long straight lines point?

Line segments are found with OpenCV's LSD detector. A segment that is nearly vertical (or, if asked, nearly
horizontal) votes for the tilt that would make it exactly vertical (or horizontal), with a weight of its length.
The answer is the strongest peak of the votes, refined by the weighted mean of the votes next to it. When there
are no usable segments the answer is 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Lines:
    min_length: float = 0.10        # shortest segment counted, as a share of the picture's shorter side
    horizontal_weight: float = 0.0  # weight of nearly horizontal segments against nearly vertical ones
    band: float = 27.0              # segments further than this from vertical (or horizontal) are ignored
    smooth: float = 0.5             # width of the smoothing of the votes, in degrees


def votes(gray: np.ndarray, p: Lines) -> tuple[np.ndarray, np.ndarray]:
    """Tilt in degrees and weight, for every segment that is close enough to vertical or horizontal."""
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    found = detector.detect(gray)[0]
    if found is None:
        return np.zeros(0), np.zeros(0)
    s = found.reshape(-1, 4).astype(np.float64)
    dx, dy = s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]
    length = np.hypot(dx, dy)
    keep = length >= p.min_length * min(gray.shape[:2])
    dx, dy, length = dx[keep], dy[keep], length[keep]
    phi = np.degrees(np.arctan2(dy, dx))                 # direction of the segment, image rows pointing down
    phi = (phi + 90.0) % 180.0 - 90.0                    # a segment has no arrow: into (-90, 90]
    from_vertical = 90.0 - np.abs(phi)                   # how far from vertical, 0 .. 90
    # a vertical segment tilted anticlockwise by t has direction 90 - t (see bins.py), so t = 90 - phi, folded
    t_v = np.where(phi >= 0, 90.0 - phi, -90.0 - phi)
    t_h = -phi
    tv_ok = from_vertical <= p.band
    th_ok = (np.abs(phi) <= p.band) & (p.horizontal_weight > 0)
    tilt = np.concatenate([t_v[tv_ok], t_h[th_ok]])
    weight = np.concatenate([length[tv_ok], p.horizontal_weight * length[th_ok]])
    return tilt, weight


def estimate(rgb: np.ndarray, p: Lines = Lines(), limit: float = 25.0) -> float:
    """The tilt of one picture in degrees, from its line segments."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    tilt, weight = votes(gray, p)
    keep = np.abs(tilt) <= limit
    tilt, weight = tilt[keep], weight[keep]
    if len(tilt) == 0:
        return 0.0
    grid = np.arange(-limit, limit + 0.25, 0.25)
    hist = np.zeros(len(grid))
    idx = np.clip(np.round((tilt + limit) / 0.25).astype(int), 0, len(grid) - 1)
    np.add.at(hist, idx, weight)
    k = np.arange(-int(4 * p.smooth / 0.25), int(4 * p.smooth / 0.25) + 1) * 0.25
    kernel = np.exp(-0.5 * (k / p.smooth) ** 2)
    hist = np.convolve(hist, kernel / kernel.sum(), mode="same")
    peak = grid[int(hist.argmax())]
    near = np.abs(tilt - peak) <= 1.5
    if not near.any():
        return float(peak)
    return float(np.average(tilt[near], weights=weight[near]))
