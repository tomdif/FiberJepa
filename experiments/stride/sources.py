"""Identify paired image endpoints and preserve a disjoint reserve."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .panel import data, identity

DOC = Path("benchmarks/hjepa/stride")
SPLITS = ("dev", "public", "reserve")


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def write(file, value):
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    file.parent.mkdir(exist_ok=True, parents=True)
    if file.exists():
        require(file.read_text() == text, f"Changed {file}")
    else:
        with file.open("x") as f:
            f.write(text)


def check(panels):
    numbers = set()
    keys = set()
    for name, n in zip(SPLITS, (40, 50, 100), strict=True):
        rows = panels[name]
        require(len(rows) == n, "Incomplete panel")
        for item in rows:
            episode = item["episode"] + (9800 if name == "public" else 0)
            require(0 <= episode < 10000 and episode not in numbers, "Episode reused")
            require((episode < 9800) == (name == "dev"), "Unexpected source")
            require(item["pair"] not in keys and 0 <= item["start"] <= 181, "Endpoints")
            keys.add(item["pair"])
            numbers.add(episode)


def source(split):
    panels = json.loads((DOC / "panels.json").read_text())
    check(panels)
    raw = data(split)
    require(identity(raw) == panels[split], "Start or goal changed")
    return raw


def prepare(dest):
    panels = {split: identity(data(split)) for split in SPLITS}
    check(panels)
    print({k: len(v) for k, v in panels.items()}, flush=True)
    write(dest / "panels.json", panels)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest", type=Path, default=DOC)
    prepare(**vars(cli.parse_args()))
