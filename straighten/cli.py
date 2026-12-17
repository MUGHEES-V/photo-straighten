"""    straighten photo.jpg --model tilt.onnx --out level.jpg

Reads the tilt, turns the photo the other way and cuts the largest rectangle with no empty corner.
Exit code 0 on success (a photo with a tilt below --leave is copied as it is), 1 for a bad argument or file, 2 when
the tilt is at the edge of what the model knows (no file is written unless --force).
"""
from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np

from .crop import largest_rectangle, straighten


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="straighten", description="Turn a tilted photo level.")
    ap.add_argument("photo")
    ap.add_argument("--model", required=True, help="the ONNX model (see tools/export_onnx.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--angle", type=float, help="turn by this tilt instead of reading it (degrees, anticlockwise positive)")
    ap.add_argument("--leave", type=float, default=0.3, help="leave the photo alone below this tilt, in degrees (default 0.3)")
    ap.add_argument("--no-crop", action="store_true", help="fill the corners by reflection instead of cutting them off")
    ap.add_argument("--force", action="store_true", help="write the file even when the tilt is at the edge of the range")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality of the output")
    args = ap.parse_args(argv)

    bgr = cv2.imread(args.photo, cv2.IMREAD_COLOR)
    if bgr is None:
        print(f"straighten: cannot read {args.photo}", file=sys.stderr)
        return 1
    rgb = bgr[:, :, ::-1]
    if args.angle is not None:
        tilt, sure, edge = args.angle, None, abs(args.angle) > 25.0
    else:
        from .onnx_model import Tilt
        r = Tilt(args.model).read(rgb)
        tilt, sure, edge = r.tilt, r.confidence, r.at_limit
    note = "" if sure is None else f" (confidence {sure:.2f})"
    if edge and not args.force:
        print(f"straighten: tilt {tilt:+.1f} degrees{note} is at the edge of the range of -25 to 25, so the photo may be "
              f"tilted further than that. Nothing written. Use --force to write it anyway.", file=sys.stderr)
        return 2
    if abs(tilt) < args.leave:
        print(f"tilt {tilt:+.2f} degrees{note}: below {args.leave}, left as it is")
        cv2.imwrite(args.out, bgr, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        return 0
    level = straighten(np.ascontiguousarray(rgb), tilt, crop=not args.no_crop)
    cv2.imwrite(args.out, level[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, args.quality])
    h, w = rgb.shape[:2]
    kept = (level.shape[0] * level.shape[1]) / (h * w)
    print(f"tilt {tilt:+.2f} degrees{note}: turned by {-tilt:+.2f}, {w}x{h} to {level.shape[1]}x{level.shape[0]} ({100 * kept:.0f}% of the area)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
