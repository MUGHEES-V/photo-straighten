"""The short clip at the top of the README: the photos of tools/demo.py, tilted, read by the model and turned level.

    python tools/clip.py --photos PHOTOS --model tilt.onnx --out media/clip.gif --mp4 clip.mp4

It uses the photos and the tilts listed in tools/demo.py, credited in tools/photos.json, and nothing else. Each photo
is tilted the way demo.py does it, then read by the model on the processor (the same call, so the same reading as
results/demo.json), then turned level in steps by `straighten.crop.straighten`, which is the whole correction: every
frame of the turn is that function at a part of the reading, and the last one is the picture of media/works.jpg or
media/misses.jpg. The photos that demo.py sorts into "works" come first, in its order, then the one miss that was read
furthest off, so the clip ends on it; the other miss is left out so that the GIF stays small. The captions give the
angle that was added, the reading and what is left over, as the README pictures do. The timing is for reading, not the
speed of the tool. Needs Pillow and ffmpeg, which the package does not.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from demo import DEMOS, GOOD
from PIL import Image, ImageDraw, ImageFont

from straighten.crop import straighten
from straighten.onnx_model import Tilt

HERE = Path(__file__).resolve().parent
DARK = (17, 20, 24)
FADE = 0.2
AREA_H = 400            # picture area at 800 px wide; the caption band is 58 px below it
WORK_LEN, MISS_LEN = 1.9, 2.5
TURN_AT, TURN_LEN = 0.9, 0.5


def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def ramp(t: float, start: float, length: float = FADE) -> float:
    return ease((t - start) / length)


def credit(info: dict) -> str:
    return f"Photo: {info['author'].split(' from ')[0]}, {info['licence']}"


def make_scenes(photos: Path, model: Tilt) -> list[dict]:
    """Tilt each demo photo, read it, and order the scenes. Same steps as `row` in tools/demo.py."""
    info = {p["file"][:-4]: p for p in json.loads((HERE / "photos.json").read_text(encoding="utf-8"))}
    scenes = []
    for file, added in DEMOS:
        photo = cv2.imread(str(photos / f"{file}.jpg"))[:, :, ::-1].copy()
        small = cv2.resize(photo, (1600, round(1600 * photo.shape[0] / photo.shape[1])), interpolation=cv2.INTER_AREA)
        tilted = straighten(small, -added)
        read = model.read(tilted).tilt
        scenes.append({"file": file, "added": added, "read": read, "tilted": tilted, "credit": credit(info[file]),
                       "works": abs(read - added) <= GOOD})
    works = [s for s in scenes if s["works"]]
    misses = sorted((s for s in scenes if not s["works"]), key=lambda s: abs(s["read"] - s["added"]))
    return works + misses[-1:]


def timeline(scenes: list[dict]) -> list[tuple[float, dict]]:
    out, t = [], 0.0
    for s in scenes:
        out.append((t, s))
        t += WORK_LEN if s["works"] else MISS_LEN
    return out + [(t, None)]


class Painter:
    def __init__(self, width: int):
        self.width = width
        self.s = width / 800
        self.area = round(AREA_H * self.s)
        self.height = self.area + round(58 * self.s)
        self.height += self.height % 2
        self.fonts = (ImageFont.load_default(size=round(21 * self.s)), ImageFont.load_default(size=round(12 * self.s)))
        self.cache: dict = {}

    def picture(self, s: dict, angle: float) -> np.ndarray:
        """The photo turned by `angle` degrees of its reading, cut as the tool cuts it, fitted into the picture area."""
        key = (s["file"], round(angle, 3))
        if key not in self.cache:
            if len(self.cache) > 64:
                self.cache.clear()
            img = straighten(s["tilted"], angle)
            h, w = img.shape[:2]
            k = min(self.width / w, self.area / h)
            self.cache[key] = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        return self.cache[key]

    def frame(self, t: float, tl: list[tuple[float, dict]]) -> np.ndarray:
        scene, start = next((s, a) for (a, s), (b, _) in zip(tl, tl[1:]) if a <= t < b)
        u = t - start
        end = WORK_LEN if scene["works"] else MISS_LEN
        turn = ease((u - TURN_AT) / TURN_LEN)
        pic = self.picture(scene, scene["read"] * turn)
        canvas = np.empty((self.height, self.width, 3), np.uint8)
        canvas[:] = DARK[::-1]
        top, left = (self.area - pic.shape[0]) // 2, (self.width - pic.shape[1]) // 2
        canvas[top:top + pic.shape[0], left:left + pic.shape[1]] = pic
        img = Image.fromarray(canvas).convert("RGBA")
        text = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(text)
        mid = self.area + (self.height - self.area) / 2
        left_over = scene["added"] - scene["read"]
        captions = [(0.0, TURN_AT, f"Tilted by {scene['added']:+.0f} degrees"),
                    (TURN_AT, end, f"Model reads {scene['read']:+.1f}. Left over: {left_over:+.1f}")]
        for a, b, caption in captions:
            alpha = min(ramp(u, a), 1 - ramp(u, b - FADE))
            if alpha > 0:
                draw.text((round(18 * self.s), mid), caption, font=self.fonts[0],
                          fill=(242, 242, 242, round(255 * alpha)), anchor="lm")
        draw.text((self.width - round(14 * self.s), mid), scene["credit"], font=self.fonts[1],
                  fill=(150, 156, 163, 255), anchor="rm")
        img.alpha_composite(text)
        return np.asarray(img.convert("RGB"))[:, :, ::-1].copy()


def render(scenes: list[dict], width: int, fps: int, folder: Path) -> int:
    painter = Painter(width)
    tl = timeline(scenes)
    n = round(tl[-1][0] * fps)
    for i in range(n):
        cv2.imwrite(str(folder / f"{i:04d}.png"), painter.frame((i + 0.5) / fps, tl))
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--photos", required=True, help="the folder of tools/fetch_photos.py")
    ap.add_argument("--model", required=True, help="the ONNX model, as for tools/demo.py")
    ap.add_argument("--out", required=True, help="the GIF")
    ap.add_argument("--mp4", help="also write an MP4 at 1280 pixels wide")
    args = ap.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg is not on the PATH")
    scenes = make_scenes(Path(args.photos), Tilt(args.model))
    for s in scenes:
        print(s["file"], f"added {s['added']:+.1f}", f"read {s['read']:+.2f}", "works" if s["works"] else "misses")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        n = render(scenes, 800, 12, Path(tmp))
        subprocess.run([ffmpeg, "-v", "error", "-y", "-framerate", "12", "-i", str(Path(tmp) / "%04d.png"), "-vf",
                        "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
                        ":diff_mode=rectangle", "-loop", "0", str(out)], check=True)
        print(out, out.stat().st_size, "bytes,", n, "frames")
    if args.mp4:
        with tempfile.TemporaryDirectory() as tmp:
            n = render(scenes, 1280, 24, Path(tmp))
            subprocess.run([ffmpeg, "-v", "error", "-y", "-framerate", "24", "-i", str(Path(tmp) / "%04d.png"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "slow", "-movflags",
                            "+faststart", "-an", args.mp4], check=True)
            print(args.mp4, Path(args.mp4).stat().st_size, "bytes,", n, "frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
