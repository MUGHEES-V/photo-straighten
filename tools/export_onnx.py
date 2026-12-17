"""Export a trained model to ONNX, check it against PyTorch, and time it on the processor.

    python tools/export_onnx.py --kind vit --weights RUN/model.pt --out RUN/tilt.onnx
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from straighten import nets
from straighten.view import SIZE


def export(model: torch.nn.Module, path: str | Path) -> None:
    model.eval()
    torch.onnx.export(model.cpu(), torch.zeros(1, 3, SIZE, SIZE), str(path), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)


def seconds(path: str | Path, runs: int = 30, threads: int = 0) -> float:
    import onnxruntime as ort
    o = ort.SessionOptions()
    if threads:
        o.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).normal(size=(1, 3, SIZE, SIZE)).astype(np.float32)
    for _ in range(3):
        s.run(None, {"input": x})
    t = []
    for _ in range(runs):
        a = time.perf_counter()
        s.run(None, {"input": x})
        t.append(time.perf_counter() - a)
    return statistics.median(t)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kind", choices=("vit", "cnn"), required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    model = nets.build(args.kind, pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    export(model, args.out)
    import onnxruntime as ort
    x = np.random.default_rng(1).normal(size=(4, 3, SIZE, SIZE)).astype(np.float32)
    ref = model.eval()(torch.from_numpy(x)).detach().numpy()
    got = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    info = {"kind": args.kind, "bytes": Path(args.out).stat().st_size, "max_difference_from_torch": float(np.abs(ref - got).max()),
            "median_seconds_one_photo": seconds(args.out), "processor": platform.processor(), "threads": "all"}
    print(json.dumps(info))
    Path(args.out).with_suffix(".json").write_text(json.dumps(info, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
