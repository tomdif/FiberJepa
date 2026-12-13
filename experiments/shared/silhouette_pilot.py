"""Reconstruct the 96 development pushes for analysis of the visual predictor."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import outline_cases as cases
from .transcript import check, sha
from .transfer import PUSH, pool, setup

FOLDER = Path("scratch/silhouettes")
PILOT = FOLDER / "diagnostic.jsonl"


def record():
    setup()
    rows = []
    with pool(PUSH, 1) as envs:
        for shape in cases.SHAPES:
            for j in range(len(cases.GROUPS)):
                items, images = cases.process(envs[0], shape, j, True)
                check(len(items) == 8, "Pilot size")
                path = cases.CACHE / ("pilot_" + cases.location(shape, j).stem + ".npz")
                if path.exists():
                    with np.load(path, allow_pickle=False) as data:
                        check(np.array_equal(data["rgb"], images), "Different pilot images")
                else:
                    cases.store(path.stem, dict(rgb=images), cases.CACHE)
                rows.extend(items)
    FOLDER.mkdir(exist_ok=True, parents=True)
    source = "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in rows)
    if not PILOT.exists():
        with PILOT.open("x") as f:
            f.write(source)
    check(PILOT.read_text() == source, "Regeneration mismatch")
    print(sha(source.encode()))


def inputs(name):
    check(name in cases.SHAPES, "Shape")
    rows = [
        r for line in PILOT.read_text().splitlines() if (r := json.loads(line))["shape"] == name
    ]
    images = []
    for j in range(len(cases.GROUPS)):
        file = cases.CACHE / ("pilot_" + cases.location(name, j).stem + ".npz")
        with np.load(file, allow_pickle=False) as data:
            images.extend(data["rgb"])
    check(len(rows) == len(images) == 32, "Expected all pilot records")
    for r, pair in zip(rows, images, strict=True):
        check(r["frames"] == [sha(im.tobytes()) for im in pair], "Wrong images")
    return rows, np.stack(images)


if __name__ == "__main__":
    record()
