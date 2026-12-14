"""Check retrieval groups independently from model rankings, without releasing original media."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import audit, spoken, spoken_data, spoken_eval, tables
from .download import digest
from .robot_data import ensure

INDEX = audit.PAPER / "spoken_keys.json"


def identity(data):
    return {k: spoken_data.identity(data[k]) for k in ("owner", "phrase", "shared")}


def keys(root, part):
    source = root / part
    files = audit.record(spoken_data.INDEX)["splits"][part]["files"]
    for name in ("links.npz", "text.npy"):
        ensure(digest(source / name) == files[name], "Changed links or caption pack")
    with np.load(source / "links.npz", allow_pickle=False) as links:
        data = {k: links[k] for k in ("owner", "shared")}
    data["phrase"] = spoken.labels(np.load(source / "text.npy", allow_pickle=False))
    return identity(data)


def check(root, write=False):
    parts = {p: keys(root, p) for p in spoken_eval.PARTS}
    tables.setfile(INDEX, dict(source=digest(spoken_data.INDEX), parts=parts), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=spoken_data.ROOT)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    check(args.root, args.write)
