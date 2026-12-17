"""Turn a full-size photo level and cut the largest rectangle that has no empty corner."""
from __future__ import annotations

import math

import cv2
import numpy as np


def largest_rectangle(w: int, h: int, angle: float) -> tuple[float, float]:
    """Width and height of the largest axis-aligned rectangle of the same shape as w x h that fits inside a
    w x h rectangle turned by `angle` degrees about its centre."""
    a = math.radians(abs(angle))
    if a < 1e-9:
        return float(w), float(h)
    sa, ca = math.sin(a), math.cos(a)
    # the scale k such that a k*w x k*h rectangle fits: all four corners (+-kw/2, +-kh/2) lie inside the turned
    # source, i.e. |x cos + y sin| <= w/2 and |-x sin + y cos| <= h/2 for the corner (kw/2, kh/2) and its mirror
    k = min(w / (w * ca + h * sa), h / (w * sa + h * ca))
    return k * w, k * h


def straighten(rgb: np.ndarray, tilt: float, crop: bool = True) -> np.ndarray:
    """Undo a tilt of `tilt` degrees (as `bins` defines it) in a full-size photo.

    The photo is turned by -tilt with Lanczos resampling, then cut to the largest centred rectangle of the
    original shape that has no empty corner. With `crop=False` the corners are filled by reflection instead.
    """
    h, w = rgb.shape[:2]
    if abs(tilt) < 1e-9:
        return rgb.copy()
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -float(tilt), 1.0)
    if not crop:
        return cv2.warpAffine(rgb, m, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    cw, ch = largest_rectangle(w, h, tilt)
    cw, ch = max(1, int(math.floor(cw))), max(1, int(math.floor(ch)))
    m[:, 2] += np.array([cw / 2 - w / 2, ch / 2 - h / 2])
    return cv2.warpAffine(rgb, m, (cw, ch), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
