"""Download the English development and training inputs for later keyword experiments."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import mswc_source as source
from .download import fetch
from .robot_data import ensure

PARTS = {"dev": 12, "train": 88}


def pin(part):
    return source.PIN.with_name(f"mswc_{part}_sources.json")


def catalog(part, root=source.SOURCE):
    spec = json.loads(pin(part).read_text())
    parent = json.loads(source.PIN.read_text())
    base = "data/splits/en/splits.tar.gz"
    keys = [base] + [f"data/opus/en/{part}/audio/{i}.tar.gz" for i in range(PARTS[part])]
    ensure(
        spec["repository"] == parent["repository"] == "MLCommons/ml_spoken_words"
        and spec["revision"] == parent["revision"]
        and spec["files"][base] == parent["files"][base]
        and set(keys) == set(spec["files"]),
        "Unrecognized source",
    )
    for key in keys:
        f = spec["files"][key]
        url = (
            f"https://huggingface.co/datasets/{spec['repository']}/resolve/{spec['revision']}/{key}"
        )
        dest = (root if key == base else root / part) / Path(key).name
        yield url, dest, f["bytes"], f["sha256"]


def run(part, root=source.SOURCE, download=False):
    files = list(catalog(part, root))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for item, _ in zip(
            files, pool.map(lambda item: fetch(item, not download), files), strict=True
        ):
            print("Verified", part, item[1].name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parts", nargs="+", choices=PARTS)
    p.add_argument("--root", type=Path, default=source.SOURCE)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    for split in args.parts:
        run(split, args.root, args.download)
