"""Paired, by-video check of choices on development trees."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.transfer.records import read, require, sha, write

from .audit import DOC

SEEDS = (0, 42, 3072)
TAGS = ("bank", "motion", "single", "direct", "branch", "embed", "gap", "endpoint", "gap_motion")
TIMES = ("early", "regular", "available")
HEADER = ("source", "shape", "fit", *TAGS)


def export(root):
    ledger = read(Path("benchmarks/artifacts/branch-models.json"))["files"]
    src = None
    rows = []
    for seed in SEEDS:
        file = root / f"validation_{seed}.npz"
        require(
            sha(file) == ledger[f"results/branch/validation/{file.name}"]["sha256"], "Audit file"
        )
        with np.load(file, allow_pickle=False) as d:
            z = d["source"]
            require(
                z.shape == (2880, 4) and (src is None or np.array_equal(src, z)), "Paired starts"
            )
            src = z
            data = np.stack([d[tag + "__" + key] for tag in TAGS for key in TIMES], 1)
            v = data.reshape(len(z), len(TAGS), 3)
            require(v.dtype == np.bool_ and (v[:, :, :-1] <= v[:, :, 1:]).all(), "Timeline")
            require((v[:, :, 1] <= d["bank__best"][:, None]).all(), "Fixed continuation")
            require((v[:, :, 2] <= d["bank__offered"][:, None]).all(), "Hindsight")
            for fields, flags in zip(z, v, strict=True):
                # First success by five, by ten, only with another continuation or none.
                timing = np.where(flags.any(-1), flags.argmax(-1) + 1, 0)
                rows.append((int(fields[0]), int(fields[3]), seed, *map(int, timing)))
    return rows


def stats(rows):
    raw = np.asarray(rows, dtype=int)
    require(raw.shape == (3 * 2880, len(HEADER)), "Population")
    data = raw.reshape(3, 2880, -1)
    require((data[:, :, 2] == np.asarray(SEEDS)[:, None]).all(), "Fit order")
    require((data[:, :, :2] == data[:1, :, :2]).all(), "Start order")
    ids, counts = np.unique(data[0, :, 0], return_counts=True)
    require(len(ids) == 720 and (counts == 4).all() and (ids % 10 == 0).all(), "Episode split")
    shape = data[0, :, 1]
    require(np.isin(shape, range(4)).all(), "Shape")
    idx = data[0, :, 0].argsort(kind="stable")
    require((np.ptp(shape[idx].reshape(-1, 4), axis=1) == 0).all(), "Shape by episode")
    code = data[:, :, 3:]
    require(np.isin(code, [0, 1, 2, 3]).all(), "Outcome")
    require((code[:, :, :1] == code[:1, :, :1]).all(), "Different proposals")
    totals = {}
    for k, key in enumerate(TIMES, 1):
        hit = (code >= 1) & (code <= k)
        totals[key] = {
            t: dict(
                hits=hit[:, :, i].sum(1).tolist(), pct=round(100 * float(hit[:, :, i].mean()), 5)
            )
            for i, t in enumerate(TAGS)
        }
    hit = ((code == 1) | (code == 2)).astype(int)
    change = hit[:, :, TAGS.index("embed"), None] - hit[:, :, :5]
    by_episode = change[:, idx, :].reshape(3, len(ids), 4, 5).sum((0, 2))
    boot = np.random.default_rng(657123)
    draws = []
    for _ in range(40):
        j = boot.integers(0, len(ids), (500, len(ids)))
        draws.append(by_episode[j].sum(1) * 100.0 / 8640)
    interval = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    comparisons = {}
    for j, k in enumerate(TAGS[:5]):
        d = change[:, :, j]
        comparisons[k] = dict(
            wins=int((d > 0).sum()),
            losses=int((d < 0).sum()),
            pp=round(100 * float(d.mean()), 5),
            ci=interval[:, j].round(5).tolist(),
            net_by_fit=d.sum(1).tolist(),
            net_by_shape=[int(d[:, shape == i].sum()) for i in range(4)],
        )
    return dict(
        starts=2880, videos=720, fits=list(SEEDS), scores=totals, embedding_minus=comparisons
    )


def run(root=None, out=None):
    csv_file = (out or DOC) / "validation.csv"
    record = (out or DOC) / "validation.json"
    if out:
        out.mkdir(parents=True, exist_ok=True)
        require(root, "Missing raw validation records")
        rows = export(root)
        with csv_file.open("x", newline="") as stream:
            f = csv.writer(stream, lineterminator="\n")
            f.writerow(HEADER)
            f.writerows(rows)
        write(record, stats(rows))
    with csv_file.open() as stream:
        reader = csv.reader(stream)
        require(tuple(next(reader)) == HEADER, "Columns")
        rows = [tuple(map(int, r)) for r in reader]
    result = stats(rows)
    require(read(record) == result, "Training evidence")
    if root:
        require(rows == export(root), "Validation changed")
    for k, r in result["embedding_minus"].items():
        print("embed minus", k, r)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("--root", type=Path)
    c.add_argument("--out", type=Path)
    run(**vars(c.parse_args()))
