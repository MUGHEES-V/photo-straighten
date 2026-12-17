"""Break the code on purpose, one line at a time, and check that the tests notice.

Each mutant is a small wrong edit to a copy of the package and tools. The test suite is run against that copy. A
mutant is caught when at least one test fails. A mutant that survives is a hole in the tests.

    python tools/mutants.py            # exit code 0 when every mutant is caught
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (file, text to find, text to put in its place, what the mistake is)
MUTANTS = [
    ('straighten/bins.py', 'BINS = np.arange(-LIMIT, LIMIT + STEP / 2, STEP, dtype=np.float32)',
     'BINS = np.arange(-LIMIT + 1, LIMIT + STEP / 2, STEP, dtype=np.float32)', 'the bins start a degree late'),
    ('straighten/bins.py', 'w = np.exp(-0.5 * ((BINS[None, :].astype(np.float64) - a) / sigma) ** 2)',
     'w = np.exp(0.5 * ((BINS[None, :].astype(np.float64) - a) / sigma) ** 2)', 'the smooth label is a dip, not a bell'),
    ('straighten/bins.py', 'w /= w.sum(axis=1, keepdims=True)', 'pass', 'the label does not add to one'),
    ('straighten/bins.py', 'near = np.abs(np.arange(len(BINS))[None, :] - top[:, None]) <= window\n        q =',
     'near = np.abs(np.arange(len(BINS))[None, :] - top[:, None]) < window\n        q =', 'the window leaves out its edge, so window 0 is empty'),
    ('straighten/bins.py', 'out = p @ BINS.astype(np.float64)', 'out = p @ BINS[::-1].astype(np.float64)', 'the mean over all bins is mirrored'),
    ('straighten/bins.py', 'return (p * near).sum(axis=1)', 'return p.max(axis=1)', 'confidence is the top bin alone'),
    ('straighten/view.py', 'shift = (rng.uniform(-0.5, 0.5, 2) if rng is not None else np.zeros(2))', 'shift = np.zeros(2)',
     'no random shift, so level pictures are sharper than turned ones'),
    ('straighten/view.py', 'CANVAS = 264 ', 'CANVAS = 240 ', 'the canvas is too small for 25 degrees: empty corners'),
    ('straighten/view.py', 'm = cv2.getRotationMatrix2D((c, c), float(angle), 2.0)', 'm = cv2.getRotationMatrix2D((c, c), -float(angle), 2.0)',
     'the turn goes the wrong way'),
    ('straighten/view.py', 'if quality is not None:', 'if False:', 'no JPEG: the block grid is turned with the picture'),
    ('straighten/view.py', 'y, x = (h - s) // 2, (w - s) // 2', 'y, x = 0, 0', 'the square is cut from the corner'),
    ('straighten/view.py', 'MEAN = np.array([0.485, 0.456, 0.406]', 'MEAN = np.array([0.5, 0.456, 0.406]', 'the first colour is normalised wrongly'),
    ('straighten/view.py', 'interp = cv2.INTER_AREA if s > CANVAS else cv2.INTER_LINEAR', 'interp = cv2.INTER_NEAREST', 'photos are shrunk without averaging'),
    ('straighten/crop.py', 'k = min(w / (w * ca + h * sa), h / (w * sa + h * ca))', 'k = max(w / (w * ca + h * sa), h / (w * sa + h * ca))',
     'the cut is too large: empty corners'),
    ('straighten/crop.py', 'm = cv2.getRotationMatrix2D((w / 2, h / 2), -float(tilt), 1.0)', 'm = cv2.getRotationMatrix2D((w / 2, h / 2), float(tilt), 1.0)',
     'the photo is turned further away from level'),
    ('straighten/crop.py', 'return rgb.copy()', 'return rgb', 'a level photo is returned as the same array'),
    ('straighten/crop.py', 'm[:, 2] += np.array([cw / 2 - w / 2, ch / 2 - h / 2])', 'm[:, 2] += np.array([0.0, 0.0])', 'the cut is not centred'),
    ('straighten/crop.py', 'cw, ch = max(1, int(math.floor(cw))), max(1, int(math.floor(ch)))', 'cw, ch = max(1, int(math.ceil(cw))) + 3, max(1, int(math.ceil(ch))) + 3',
     'the cut is a few pixels too large'),
    ('straighten/lines.py', 't_h = -phi', 't_h = phi', 'horizontal lines vote for the wrong sign'),
    ('straighten/lines.py', 't_v = np.where(phi >= 0, 90.0 - phi, -90.0 - phi)', 't_v = 90.0 - phi', 'verticals leaning one way are lost'),
    ('straighten/lines.py', 'keep = length >= p.min_length * min(gray.shape[:2])', 'keep = length >= 0', 'short segments are counted'),
    ('straighten/lines.py', 'if len(tilt) == 0:\n        return 0.0', 'if len(tilt) == 0:\n        return 1.0', 'no lines gives a tilt'),
    ('straighten/lines.py', 'keep = np.abs(tilt) <= limit', 'keep = np.abs(tilt) <= 1000', 'answers outside the range are allowed'),
    ('straighten/lines.py', 'np.add.at(hist, idx, weight)', 'np.add.at(hist, idx, 1.0)', 'a short segment counts as much as a long one'),
    ('straighten/onnx_model.py', 'bool(abs(tilt) >= BINS[-1] - 1.0)', 'False', 'the edge of the range is never reported'),
    ('straighten/onnx_model.py', 'view(to_canvas(rgb), 0.0, None)', 'view(to_canvas(rgb)[::-1], 0.0, None)', 'the photo is read upside down'),
    ('straighten/cli.py', 'if edge and not args.force:', 'if edge:', '--force does nothing'),
    ('straighten/cli.py', 'if abs(tilt) < args.leave:', 'if abs(tilt) < 0:', 'a tiny tilt is turned anyway'),
    ('straighten/cli.py', 'level = straighten(np.ascontiguousarray(rgb), tilt,', 'level = straighten(np.ascontiguousarray(rgb), -tilt,', 'the photo is turned the wrong way'),
    ('straighten/cli.py', 'tilt, sure, edge = args.angle, None, abs(args.angle) > 25.0', 'tilt, sure, edge = args.angle, None, abs(args.angle) > 250.0',
     'a hand-given angle beyond 25 degrees is accepted'),
    ('straighten/cli.py', 'print(f"straighten: cannot read {args.photo}", file=sys.stderr)\n        return 1', 'print(f"straighten: cannot read {args.photo}", file=sys.stderr)\n        return 0',
     'an unreadable file is not an error'),
    ('straighten/nets.py', 'return self.head(torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1))', 'return self.head(torch.cat([h[:, 0], h[:, 0]], dim=1))',
     'the patch tokens are ignored'),
    ('tools/_data.py', '% 100', '% 10', 'the split shares are wrong'),
    ('tools/_data.py', '.uniform(-limit, limit, n)', '.uniform(0, limit, n)', 'test angles are only one way'),

    ('tools/_data.py', 'return idx[np.argsort(key)]', 'return idx', 'the training order is not shuffled'),
    ('tools/_metrics.py', '"within1": float((a <= 1).mean())', '"within1": float((a < 1).mean())', 'within one degree leaves out one degree'),
    ('tools/_metrics.py', 'e = np.asarray(pred, dtype=np.float64) - np.asarray(truth, dtype=np.float64)', 'e = np.asarray(truth, dtype=np.float64) - np.asarray(pred, dtype=np.float64)',
     'the bias has the wrong sign'),
    ('tools/york_roll.py', 'return tilt_of_direction(-float(v[0]), float(v[1]))', 'return tilt_of_direction(float(v[0]), float(v[1]))', 'the database frame is read with x to the right'),
    ('tools/york_roll.py', 'return math.degrees(math.atan2(-dx, -dy))', 'return math.degrees(math.atan2(dx, -dy))', 'the York tilt has the wrong sign'),
    ('tools/_sets.py', 'return -math.degrees(math.atan2(u[0], u[2]))', 'return math.degrees(math.atan2(u[0], u[2]))', 'the SUN RGB-D tilt has the wrong sign'),
    ('tools/_sets.py', '.reshape(3, 4)[2, :3]', '.reshape(3, 4)[1, :3]', 'the wrong row of the tilt matrix is used'),
    ('tools/train.py', 'float(np.clip(rng.normal(0, 4.0), -LIMIT, LIMIT))', 'float(np.clip(rng.normal(0, 14.0), -LIMIT, LIMIT))', 'training angles are not concentrated near zero'),
    ('tools/train.py', 'canvas = canvas[:, ::-1]', 'canvas = canvas[::-1]', 'the mirrored photos are upside down'),
]

NEEDS_TORCH = ("nets.py", "train.py", "export_onnx.py")


def run_tests(work: Path, torch_tests: bool) -> bool:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(work), str(ROOT / "tests"), str(work / "tools")])
    pick = [str(ROOT / "tests" / "test_nets.py")] if torch_tests else [str(ROOT / "tests"), "--ignore", str(ROOT / "tests" / "test_nets.py")]
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *pick, "--rootdir", str(work), "-c", os.devnull],
                          cwd=work, env=env, capture_output=True, text=True)
    return done.returncode == 0


def main() -> int:
    survivors = []
    ignore = shutil.ignore_patterns("__pycache__")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clean = tmp / "clean"
        shutil.copytree(ROOT / "straighten", clean / "straighten", ignore=ignore)
        shutil.copytree(ROOT / "tools", clean / "tools", ignore=ignore)
        if not (run_tests(clean, False) and run_tests(clean, True)):
            print("the tests fail on the unbroken copy; nothing can be concluded")
            return 2
        for n, (name, find, put, what) in enumerate(MUTANTS, start=1):
            work = tmp / f"m{n}"
            shutil.copytree(clean, work)
            path = work / name
            text = path.read_text(encoding="utf-8")
            if text.count(find) != 1:
                print(f"{n:2d}. NOT APPLIED ({name}): the text to change was found {text.count(find)} times: {what}")
                survivors.append(what)
                continue
            path.write_text(text.replace(find, put), encoding="utf-8")
            caught = not run_tests(work, Path(name).name in NEEDS_TORCH)
            print(f"{n:2d}. {'caught  ' if caught else 'SURVIVED'} {name}: {what}", flush=True)
            if not caught:
                survivors.append(what)
            shutil.rmtree(work, ignore_errors=True)
    print(f"{len(MUTANTS) - len(survivors)} of {len(MUTANTS)} caught")
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main())
