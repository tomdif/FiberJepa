"""Fetch only the public English test audio shards and the publisher's split index."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .download import fetch
from .robot_data import ensure

PIN = Path("benchmarks/multimodal/mswc_sources.json")
SOURCE = Path("sources/mswc")


def catalog(root=SOURCE):
    d = json.loads(PIN.read_text())
    ensure(
        d["repository"] == "MLCommons/ml_spoken_words" and len(d["revision"]) == 40, "Wrong source"
    )
    keys = ["data/splits/en/splits.tar.gz"] + [
        f"data/opus/en/test/audio/{i}.tar.gz" for i in range(12)
    ]
    ensure(set(keys) == set(d["files"]), "Expected exactly the English evaluation shards")
    for name in keys:
        meta = d["files"][name]
        url = f"https://huggingface.co/datasets/{d['repository']}/resolve/{d['revision']}/{name}"
        yield url, root / Path(name).name, meta["bytes"], meta["sha256"]


def run(root, download=False):
    files = list(catalog(root))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row, done in zip(
            files, pool.map(lambda rec: fetch(rec, not download), files), strict=True
        ):
            print("Verified", row[1].name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=SOURCE)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    run(a.root, a.download)
