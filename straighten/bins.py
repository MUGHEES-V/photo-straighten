"""Angle bins, the smooth training label and the reading of an answer.

The tilt is the angle in degrees by which a photo has been turned anticlockwise as it is displayed. A photo with
tilt +3 has its verticals leaning to the left at the top. To level it, turn it by -3.
"""
from __future__ import annotations

import numpy as np

LIMIT = 25.0                     # the range the model is trained for, in degrees
STEP = 0.5
BINS = np.arange(-LIMIT, LIMIT + STEP / 2, STEP, dtype=np.float32)       # 101 bin centres
SIGMA = 1.0                      # width of the smooth label, in degrees


def soft_label(angle: np.ndarray | float, sigma: float = SIGMA) -> np.ndarray:
    """A bell around the true angle, over the bins, adding to 1. A near miss costs less than a far one."""
    a = np.atleast_1d(np.asarray(angle, dtype=np.float64))[:, None]
    w = np.exp(-0.5 * ((BINS[None, :].astype(np.float64) - a) / sigma) ** 2)
    w /= w.sum(axis=1, keepdims=True)
    return w.astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def decode(logits: np.ndarray, window: int | None = 4) -> np.ndarray:
    """The angle in degrees from bin scores, shape (N, 101) or (101,).

    The mean of the answer's probabilities over the bins within `window` bins of the most likely one. `window=0`
    is the most likely bin alone; `window=None` is the mean over all bins, which pulls an unsure answer to zero.
    """
    p = softmax(np.atleast_2d(np.asarray(logits, dtype=np.float64)))
    if window is None:
        out = p @ BINS.astype(np.float64)
    else:
        top = p.argmax(axis=1)
        near = np.abs(np.arange(len(BINS))[None, :] - top[:, None]) <= window
        q = np.where(near, p, 0.0)
        out = (q @ BINS.astype(np.float64)) / q.sum(axis=1)
    return out.astype(np.float32) if np.ndim(logits) > 1 else float(out[0])


def confidence(logits: np.ndarray, window: int = 4) -> np.ndarray:
    """The probability held by the bins around the most likely one."""
    p = softmax(np.atleast_2d(np.asarray(logits, dtype=np.float64)))
    top = p.argmax(axis=1)
    near = np.abs(np.arange(len(BINS))[None, :] - top[:, None]) <= window
    return (p * near).sum(axis=1)
