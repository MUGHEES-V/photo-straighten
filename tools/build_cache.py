"""Make the cache of upright training photos from the Places365 parquet files.

    python tools/build_cache.py --raw RAW --out CACHE

Takes 500 photos (five row groups of 100) from each scene category in tools/categories.json (rooms, and buildings
seen from outside), reading only those parts of the Hugging Face copy of Places365, and writes `photos.bin` and `photos.npz` (see tools/_data.py). The split of each photo into train, tune and test is made
from a hash of its id.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import _data
import _remote

HERE = Path(__file__).resolve().parent


PLACES = "https://huggingface.co/datasets/ljnlonoljpiljm/places365-256px/resolve/main/data/train-{:05d}-of-00039.parquet"
PER_CATEGORY = 5            # row groups of 100 photos taken from each kept category


def open_shard(raw: Path, n: int):
    local = raw / f"places-{n}.parquet"
    return pq.ParquetFile(local) if local.exists() else pq.ParquetFile(_remote.RangeFile(PLACES.format(n)))


def plan(raw: Path, keep: set[int]) -> dict[int, list[int]]:
    """Which row groups of which shard to take. The Hugging Face copy is sorted by category, so a category lies in
    one or two shards and each row group holds one category (or two at a boundary, which are skipped)."""
    def footer(n):
        md = open_shard(raw, n).metadata
        li = [md.schema.column(i).name for i in range(md.num_columns)].index("label")
        return n, [(g, md.row_group(g).column(li).statistics) for g in range(md.num_row_groups)]
    with ThreadPoolExecutor(6) as ex:
        shards = sorted(ex.map(footer, range(39)))
    taken: dict[int, int] = {}
    chosen: dict[int, list[int]] = {}
    for n, groups in shards:
        for g, st in groups:
            if st.min == st.max and st.min in keep and taken.get(st.min, 0) < PER_CATEGORY:
                taken[st.min] = taken.get(st.min, 0) + 1
                chosen.setdefault(n, []).append(g)
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", required=True, help="folder that may hold places-N.parquet files; other shards are read over HTTP")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    keep = {int(k) for k in json.loads((HERE / "categories.json").read_text())["categories"]}
    out, raw = Path(args.out), Path(args.raw)
    out.mkdir(parents=True, exist_ok=True)
    chosen = plan(raw, keep)
    print({n: len(g) for n, g in chosen.items()}, flush=True)

    def read(n):
        pf = open_shard(raw, n)
        rows = []
        for g in chosen[n]:
            t = pf.read_row_group(g, columns=["image", "label"])
            rows += [(img["bytes"], lab) for img, lab in zip(t.column("image").to_pylist(), t.column("label").to_pylist())]
        return n, rows

    offsets, ids, splits, labels = [0], [], [], []
    with open(out / "photos.bin", "wb") as f, ThreadPoolExecutor(5) as ex:
        for n, rows in ex.map(read, sorted(chosen)):
            for k, (data, lab) in enumerate(rows):
                f.write(data)
                offsets.append(offsets[-1] + len(data))
                pid = f"places-{n}-{k}-{lab}"
                ids.append(pid)
                splits.append(_data.split_of(pid))
                labels.append(lab)
            print(f"shard {n}: {len(ids)} photos so far", flush=True)
    np.savez(out / "photos.npz", offsets=np.array(offsets, dtype=np.int64), ids=np.array(ids), splits=np.array(splits), labels=np.array(labels))
    counts = {s: int(np.sum(np.array(splits) == s)) for s in _data.SPLITS}
    print(counts)
    digest = hashlib.sha256((out / "photos.bin").read_bytes()).hexdigest()
    (out / "counts.json").write_text(json.dumps({"photos": len(ids), "categories": len(set(labels)), "sha256_of_photos_bin": digest, **counts}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
