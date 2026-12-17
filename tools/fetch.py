"""Download the public data this repo uses, and check each file against the SHA-256 recorded in tools/sources.json.

    python tools/fetch.py --out /path/to/raw --places 0 1 2 --sun 1 2 --york

- Places365 training pictures at 256 px, from a Hugging Face copy, as parquet files (`--places` takes shard numbers).
- SUN RGB-D, from a Hugging Face copy, only the test parquet shards (`--sun` takes shard numbers 0 to 3).
- York Urban Line Segment Database, from its authors.

None of this is in the repo, and no picture from it is published. A download that was cut off is resumed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
# The revisions the run used, so that a later change to a copy cannot change what is fetched.
REV = {"ljnlonoljpiljm/places365-256px": "2bcb4953a4cd2081ace0c81c97081891551128a2",
       "dronefreak/SUN-RGBD": "a4fb008c82869124bf49ab2330e9bd2f05eb6280"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def get(url: str, dest: Path, expect: dict) -> bool:
    have = dest.stat().st_size if dest.exists() else 0
    if have < expect["bytes"]:
        req = urllib.request.Request(url, headers={"User-Agent": "photo-straighten-fetch/0.1", **({"Range": f"bytes={have}-"} if have else {})})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "ab" if have else "wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
    ok = sha256(dest) == expect["sha256"]
    print(f"{dest.name}: {'ok' if ok else 'WRONG CHECKSUM'}", flush=True)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--places", type=int, nargs="*", default=[])
    ap.add_argument("--sun", type=int, nargs="*", default=[])
    ap.add_argument("--sun-train", type=int, nargs="*", default=[], help="SUN RGB-D training shards, used only to settle the sign convention")
    ap.add_argument("--york", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    good = True
    for n in args.places:
        path = f"data/train-{n:05d}-of-00039.parquet"
        good &= get(HF.format(repo="ljnlonoljpiljm/places365-256px", rev=REV["ljnlonoljpiljm/places365-256px"], path=path), out / f"places-{n}.parquet", src["ljnlonoljpiljm/places365-256px"][path])
    for n in args.sun:
        path = f"data/test-{n:05d}-of-00004.parquet"
        good &= get(HF.format(repo="dronefreak/SUN-RGBD", rev=REV["dronefreak/SUN-RGBD"], path=path), out / f"sun-test-{n}.parquet", src["dronefreak/SUN-RGBD"][path])
    for n in args.sun_train:
        path = f"data/train-{n:05d}-of-00004.parquet"
        good &= get(HF.format(repo="dronefreak/SUN-RGBD", rev=REV["dronefreak/SUN-RGBD"], path=path), out / f"sun-train-{n}.parquet", src["dronefreak/SUN-RGBD"][path])
    if args.york:
        good &= get(src["york"]["url"], out / "york.zip", src["york"])
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
