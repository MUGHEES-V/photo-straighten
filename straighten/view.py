"""One path from a photo to the picture the network sees. Training, testing and the command line all use it.

A rotated picture carries marks that have nothing to do with tilt: blur from resampling, black corners, a smaller
crop. If tilted pictures had them and level pictures did not, a network could learn the marks. So here:

- every picture, a level one included, is cut from a larger square by the same affine warp, at the same scale,
  with a random shift of a fraction of a pixel, so that level pictures are as blurred as turned ones;
- the cut is the same size at every angle, and it is the largest square that stays inside the source at 25 degrees,
  so no angle shows a border or needs a different crop;
- the result goes through JPEG compression, so the 8 x 8 block grid is upright in every picture. (Turning a JPEG
  turns its block grid, which a network could read.)
"""
from __future__ import annotations

import math

import cv2
import numpy as np

SIZE = 196                       # the network's input, 14 x 14 patches of 14 pixels
CANVAS = 264                     # the square that is cut from; 264 / (cos 25 + sin 25) = 198.7 > 196
JPEG_QUALITY = 85


def to_canvas(rgb: np.ndarray) -> np.ndarray:
    """The largest centred square of a photo, as CANVAS x CANVAS pixels."""
    h, w = rgb.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    sq = rgb[y:y + s, x:x + s]
    interp = cv2.INTER_AREA if s > CANVAS else cv2.INTER_LINEAR
    return cv2.resize(sq, (CANVAS, CANVAS), interpolation=interp)


def view(canvas: np.ndarray, angle: float = 0.0, rng: np.random.Generator | None = None,
         quality: int | None = JPEG_QUALITY, interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """SIZE x SIZE pixels of `canvas` turned anticlockwise by `angle` degrees (positive = anticlockwise as displayed).

    `rng` gives the random shift of a fraction of a pixel; without it the shift is zero. `quality=None` skips JPEG.
    """
    c = CANVAS / 2
    # The warp is made at twice the size and shrunk by averaging 2 x 2 pixels. Done in one step at the final size,
    # a level picture would be resampled at one fractional position everywhere (sharp or soft, depending on the
    # shift) and a turned one at a mixture of positions, which would tell them apart.
    m = cv2.getRotationMatrix2D((c, c), float(angle), 2.0)
    shift = (rng.uniform(-0.5, 0.5, 2) if rng is not None else np.zeros(2))
    m[:, 2] += (SIZE - c) + 2 * shift                  # the centre of the canvas goes to the centre of the big picture
    big = cv2.warpAffine(canvas, m, (2 * SIZE, 2 * SIZE), flags=interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    out = cv2.resize(big, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    if quality is not None:
        ok, buf = cv2.imencode(".jpg", out[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
    return np.ascontiguousarray(out)


def has_border(angle: float, margin: float = 0.5) -> bool:
    """Whether a view at this angle would reach outside the canvas (it must not, for |angle| <= 25)."""
    a = math.radians(abs(angle))
    return SIZE + 2 * margin > CANVAS / (math.cos(a) + math.sin(a))


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_input(views: np.ndarray) -> np.ndarray:
    """uint8 views (N, SIZE, SIZE, 3) or one view, to float32 (N, 3, SIZE, SIZE), normalised."""
    v = np.asarray(views)
    if v.ndim == 3:
        v = v[None]
    x = (v.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))
