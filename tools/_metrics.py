"""Plain error figures, shared by tuning, evaluation and the tables."""
from __future__ import annotations

import numpy as np


def summary(pred, truth) -> dict:
    e = np.asarray(pred, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    a = np.abs(e)
    return {"n": int(len(a)), "mae": float(a.mean()), "median": float(np.median(a)), "within1": float((a <= 1).mean()),
            "within5": float((a <= 5).mean()), "bias": float(e.mean()), "p90": float(np.percentile(a, 90)), "worst": float(a.max())}
