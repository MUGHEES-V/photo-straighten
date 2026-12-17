"""Shared data code: the cache of upright training photos, and the sets the tests are made from.

The cache is two files made by tools/build_cache.py: `photos.bin` (the photos' JPEG bytes one after another) and
`photos.npz` (offsets, an id for each photo, and the split each photo belongs to).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from straighten.view import to_canvas, view

SPLITS = ("train", "tune", "test")


def split_of(photo_id: str) -> str:
    """Train, tune or test, from a hash of the photo's id, so that the split never depends on order or on the run.
    92% train, 2% tune, 6% test."""
    h = int(hashlib.sha256(photo_id.encode()).hexdigest()[:8], 16) % 100
    return "tune" if h < 2 else "test" if h < 8 else "train"


class Cache:
    def __init__(self, root: str | Path):
        root = Path(root)
        z = np.load(root / "photos.npz", allow_pickle=False)
        self.offsets, self.ids, self.splits = z["offsets"], z["ids"], z["splits"]
        self.bin = np.memmap(root / "photos.bin", dtype=np.uint8, mode="r")

    def indices(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.splits == split)

    def rgb(self, i: int) -> np.ndarray:
        raw = np.asarray(self.bin[self.offsets[i]:self.offsets[i + 1]])
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)[:, :, ::-1]

    def canvas(self, i: int) -> np.ndarray:
        return to_canvas(self.rgb(i))


def train_order(cache: Cache) -> np.ndarray:
    """The training photos in a fixed shuffled order. The quarter and the half are the first part of it, so the
    smaller sets are inside the larger ones."""
    idx = cache.indices("train")
    key = np.array([hashlib.sha256(("order" + str(cache.ids[i])).encode()).hexdigest() for i in idx])
    return idx[np.argsort(key)]


def tilt_angles(n: int, seed: int, limit: float = 25.0) -> np.ndarray:
    """Fixed test angles, uniform over -limit..limit."""
    return np.random.default_rng(seed).uniform(-limit, limit, n).astype(np.float32)


def make_views(canvases: list[np.ndarray], angles: np.ndarray, seed: int, quality: int | None = 85) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([view(c, float(a), rng, quality) for c, a in zip(canvases, angles)])
