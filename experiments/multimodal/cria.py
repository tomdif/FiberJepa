"""Acquire wrist video and time series for all eighteen CRIA tasks, with SHA-256 checks."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .download import fetch

MANIFEST = Path("benchmarks/multimodal/cria.json")
EPISODES = 2852
EXPRESSION = re.compile(
    r"([a-z0-9_]+/[a-z0-9_]+)/(data|videos/wrist)/chunk-000/episode_(\d{6})\.(parquet|mp4)"
)


def catalog(root):
    spec = json.loads(MANIFEST.read_text())
    if (
        spec["repository"] != "Joringell/CRIA"
        or spec["revision"] != "af288f2a470189c3991db73873f9d64171620a43"
        or len(spec["files"]) != 2 * EPISODES
    ):
        raise ValueError("Wrong CRIA revision")
    result = {}
    for name, (size, sha) in spec["files"].items():
        found = EXPRESSION.fullmatch(name)
        if not found:
            raise ValueError("Invalid CRIA file")
        task, kind, ep, ext = found.groups()
        if (kind == "data") != (ext == "parquet"):
            raise ValueError("Invalid format")
        url = f"https://huggingface.co/datasets/{spec['repository']}/resolve/{spec['revision']}/{name}"
        result.setdefault((task, int(ep)), {})[ext] = (url, root / "cria" / name, size, sha)
    if len(result) != EPISODES or not all(
        set(row) == {"parquet", "mp4"} for row in result.values()
    ):
        raise ValueError("Missing data")
    return result


def run(root, workers, check):
    records = [item for row in catalog(root).values() for item in row.values()]
    if not 1 <= workers <= 8:
        raise ValueError("Use one to eight workers")
    print(len(records), "objects,", sum(r[2] for r in records), "bytes", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, _ in enumerate(pool.map(lambda v: fetch(v, check), records), 1):
            if n % 200 == 0 or n == len(records):
                print(n, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("sources"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
