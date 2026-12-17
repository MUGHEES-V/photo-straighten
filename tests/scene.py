"""Drawn pictures with known geometry, and a stand-in ONNX model, so that the tests need no photo and no download."""
from __future__ import annotations

import cv2
import numpy as np

from straighten.bins import BINS


def building(size: int = 400, seed: int = 0) -> np.ndarray:
    """A drawn wall of windows and a floor line: many long exact verticals and horizontals, with some texture."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 200, np.uint8)
    img += rng.integers(0, 12, img.shape, dtype=np.uint8)
    step = size // 6
    for i in range(1, 6):
        for j in range(1, 6):
            x0, y0 = i * step - step // 3, j * step - step // 3
            cv2.rectangle(img, (x0, y0), (x0 + step // 2, y0 + step // 2), (40, 50, 70), -1)
    cv2.line(img, (0, int(size * 0.92)), (size, int(size * 0.92)), (20, 20, 20), 3)
    cv2.line(img, (int(size * 0.05), 0), (int(size * 0.05), size), (20, 20, 20), 3)
    return img


def noise(size: int = 264, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (size, size, 3), dtype=np.uint8)


def constant_model(path, angle: float) -> None:
    """An ONNX file that answers every picture with the bins around `angle`. A stand-in for the network."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    bump = np.exp(-0.5 * ((BINS - angle) / 1.0) ** 2) * 10
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["bump"], value=numpy_helper.from_array(bump.astype(np.float32).reshape(1, -1))),
         helper.make_node("Identity", ["bump"], ["logits"])],
        "stand_in",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 3, 196, 196])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, len(BINS)])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))
