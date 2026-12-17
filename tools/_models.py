"""Run the models and baselines on a batch of views and turn their answers into angles."""
from __future__ import annotations

import numpy as np

from straighten.bins import decode
from straighten.lines import Lines, estimate
from straighten.view import to_input


def onnx_session(path, threads: int = 0):
    import onnxruntime as ort
    o = ort.SessionOptions()
    if threads:
        o.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def logits(session, views: np.ndarray, batch: int = 32) -> np.ndarray:
    name = session.get_inputs()[0].name
    return np.concatenate([session.run(None, {name: to_input(views[s:s + batch])})[0] for s in range(0, len(views), batch)])


def network(session, views: np.ndarray, window) -> np.ndarray:
    return decode(logits(session, views), window)


def lines(views: np.ndarray, params: dict) -> np.ndarray:
    p = Lines(**params)
    return np.array([estimate(v, p) for v in views])


def zero(views: np.ndarray) -> np.ndarray:
    return np.zeros(len(views))
