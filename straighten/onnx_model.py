"""The network, run with ONNX Runtime on the processor. No PyTorch is needed to use it."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bins import BINS, confidence, decode
from .view import CANVAS, SIZE, to_canvas, to_input, view


@dataclass
class Reading:
    tilt: float            # degrees, as bins.py defines it
    confidence: float      # probability held by the bins near the answer
    at_limit: bool         # the answer is at the edge of the trained range, so the photo may be tilted further


class Tilt:
    def __init__(self, path: str, threads: int = 0):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.name = self.session.get_inputs()[0].name

    def logits(self, views: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.name: to_input(views)})[0]

    def read(self, rgb: np.ndarray, window: int = 4) -> Reading:
        """The tilt of one photo (RGB, uint8, any size). It goes through the same `view` path as in training."""
        logits = self.logits(view(to_canvas(rgb), 0.0, None)[None])
        tilt = float(decode(logits, window)[0])
        return Reading(tilt, float(confidence(logits, window)[0]), bool(abs(tilt) >= BINS[-1] - 1.0))
