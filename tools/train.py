"""Train one angle model on upright photos turned by random known angles.

    python D:/github_work/gpu_run.py --name photo-straighten-vit -- python tools/train.py --kind vit --cache CACHE --out RUN

`--fraction` takes the first part of the fixed shuffled order of the training photos (0.25, 0.5 or 1), with the same
number of steps, so that only the number of different photos changes. Every step shows each photo at a new random
angle, a new shift, a new JPEG quality and sometimes mirrored.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

import _data
from straighten import nets
from straighten.bins import BINS, LIMIT, decode, soft_label
from straighten.view import MEAN, STD, to_input, view


class Turned(torch.utils.data.Dataset):
    def __init__(self, cache: _data.Cache, photos: np.ndarray, size: int, seed: int, start: int = 0):
        self.cache, self.photos, self.size, self.seed, self.start = cache, photos, size, seed, start

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, k: int):
        k += self.start                      # a resumed run carries on with the pictures it had not yet seen
        n = len(self.photos)
        order = np.random.default_rng(self.seed * 1000 + k // n).permutation(n)
        rng = np.random.default_rng(self.seed * 10_000_019 + k)
        canvas = self.cache.canvas(int(self.photos[order[k % n]]))
        if rng.random() < 0.5:
            canvas = canvas[:, ::-1]
        # half the angles are spread over the whole range, half are near zero, where most real photos are
        angle = rng.uniform(-LIMIT, LIMIT) if rng.random() < 0.5 else float(np.clip(rng.normal(0, 4.0), -LIMIT, LIMIT))
        interp = cv2.INTER_LINEAR if rng.random() < 0.5 else cv2.INTER_CUBIC
        v = view(np.ascontiguousarray(canvas), angle, rng, int(rng.integers(60, 96)), interp)
        return torch.from_numpy(v), torch.from_numpy(soft_label(angle)[0])        # uint8, normalised on the GPU


def normalise(x: torch.Tensor) -> torch.Tensor:
    """uint8 (N, H, W, 3) on the GPU to normalised float (N, 3, H, W), as view.to_input does on the processor."""
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x.permute(0, 3, 1, 2).float() / 255.0 - mean) / std


def evaluate(model, cache, photos, device, n=1000) -> dict:
    photos = photos[:n]
    angles = _data.tilt_angles(len(photos), seed=7)
    views = _data.make_views([cache.canvas(int(i)) for i in photos], angles, seed=8)
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(views), 250):
            out.append(model(torch.from_numpy(to_input(views[s:s + 250])).to(device)).float().cpu().numpy())
    model.train()
    err = np.abs(decode(np.concatenate(out), 4) - angles)
    return {"mae": float(err.mean()), "within1": float((err <= 1).mean()), "within5": float((err <= 5).mean())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kind", choices=("vit", "cnn"), required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = "cuda"
    cache = _data.Cache(args.cache)
    order = _data.train_order(cache)
    photos = order[: round(len(order) * args.fraction)]
    tune = cache.indices("tune")
    print(f"{len(photos)} training photos of {len(order)}, {len(tune)} tuning photos", flush=True)

    model = nets.build(args.kind).to(device)
    if args.kind == "cnn":
        model = model.to(memory_format=torch.channels_last)
    lr = args.lr or (3e-5 if args.kind == "vit" else 5e-4)
    head = [p for n, p in model.named_parameters() if n.startswith(("head", "net.fc", "net.classifier.3"))]
    rest = [p for n, p in model.named_parameters() if not n.startswith(("head", "net.fc", "net.classifier.3"))]
    opt = torch.optim.AdamW([{"params": rest, "lr": lr}, {"params": head, "lr": lr * 10}], weight_decay=0.05)
    base = [g["lr"] for g in opt.param_groups]
    done, log = 0, []
    if (out / "checkpoint.pt").exists():            # carry on after an interruption
        ck = torch.load(out / "checkpoint.pt", map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); done, log = ck["step"], ck["log"]
        print(f"resumed at step {done}", flush=True)
    data = Turned(cache, photos, (args.steps - done) * args.batch, args.seed, start=done * args.batch)
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                                         persistent_workers=True, prefetch_factor=4, drop_last=True)
    t0, run = time.time(), 0.0
    model.train()
    for step, (x, y) in enumerate(loader, done + 1):
        warm = min(1.0, step / 300)
        decay = 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * warm * decay
        x, y = normalise(x.to(device, non_blocking=True)), y.to(device, non_blocking=True)
        if args.kind == "cnn":
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = -(y * torch.log_softmax(logits.float(), dim=1)).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 500 == 0 or step == args.steps:
            ev = evaluate(model, cache, tune, device)
            log.append({"step": step, "loss": run, "seconds": time.time() - t0, **ev})
            print(json.dumps(log[-1]), flush=True)
        if step % 2000 == 0 and step < args.steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "log": log}, out / "checkpoint.pt")
    torch.save(model.state_dict(), out / "model.pt")
    (out / "train_log.json").write_text(json.dumps({"args": vars(args), "photos": len(photos), "log": log}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
