"""The photos of the different-source test sets, read from the files fetch.py downloaded.

York Urban DB: the tilt of each photo comes from tools/york_roll.py (results/york_roll.json).
SUN RGB-D (Kinect v1 photos only, from the NYU and B3DO parts): the tilt is the lean of the gravity direction
that the data gives for the camera (`extrinsics`, the tilt matrix), seen at the centre of the picture.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from straighten.view import to_canvas

SUN_SOURCES = ("NYUdata", "b3dodata")           # Kinect v1: the camera's own accelerometer gives gravity


def gravity_tilt(extrinsics) -> float:
    """Tilt in degrees (bins.py convention) from the 3 x 4 tilt matrix of SUN RGB-D.

    The matrix turns camera coordinates (x right, depth, up) into gravity-aligned ones. Its third row is the
    direction of 'up' in the camera frame, and (x, up) of it is how 'up' is drawn at the centre of the picture.
    """
    u = np.asarray(extrinsics, dtype=np.float64).reshape(3, 4)[2, :3]
    return -math.degrees(math.atan2(u[0], u[2]))


def york(york_dir: str | Path, roll_json: str | Path) -> list[dict]:
    rolls = {r["name"]: r["tilt_from_vector"] for r in json.loads(Path(roll_json).read_text())["photos"]}
    out = []
    for name, tilt in rolls.items():
        bgr = cv2.imread(str(Path(york_dir) / name / f"{name}.jpg"), cv2.IMREAD_COLOR)
        out.append({"id": name, "canvas": to_canvas(bgr[:, :, ::-1]), "tilt": float(tilt)})
    return out


MAX_SUN_TILT = 10.0                              # photos with a larger measured tilt are left out, see PROTOCOL.md


def sun(parquets: list[str | Path], max_tilt: float = MAX_SUN_TILT) -> list[dict]:
    import pyarrow.parquet as pq
    out = []
    for path in parquets:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["image", "source", "path", "extrinsics"]):
            for row in batch.to_pylist():
                if row["source"] in SUN_SOURCES and abs(gravity_tilt(row["extrinsics"])) <= max_tilt:
                    rgb = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
                    out.append({"id": row["path"], "canvas": to_canvas(rgb), "tilt": gravity_tilt(row["extrinsics"])})
    return out
