"""Audit all four 25-command searches, five corner paths and their descendants."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.transfer.design import HOLD, STEPS
from experiments.transfer.records import read, require, sha

from .boundary_report import OUT, closest
from .branches import WIDTHS, check
from .development import DRAW, inputs, load
from .statistics import grade
from .wedge import BASE, JAM, SEEDS, STDS, N

OUTPUT = OUT / "beam.json"
MANIFEST = OUT.parents[1] / "artifacts/tempo-beam.json"
HORIZONS = range(31, 20, -1)


def missing():
    with (OUT / "misses.csv").open() as f:
        rows = list(csv.DictReader(f))
    ids = [(int(v["pair"]), int(v["task"])) for v in rows if not 0 < int(v["hold"]) <= STEPS]
    require(sorted(set(ids)) == ids and len(ids) == 96, "Expected remaining misses")
    return ids


def clean(data, body, row, size, budget):
    commands = np.asarray(data["actions"]).reshape(size, budget, 2)
    pose = np.asarray(data["pose"]).reshape(size, budget, 3)
    require(
        np.isfinite(commands).all() and np.abs(commands).max() <= 1 and np.isfinite(pose).all(),
        "Command bounds or pose",
    )
    a, h = grade(np.repeat(row, size, axis=0), body, pose)
    require(np.array_equal(data["first"].reshape(size), a), "Entry")
    require(np.array_equal(data["hold"].reshape(size), h), "Hold")
    return h.tolist()


def export(folder):
    ids = missing()
    draw = inputs(DRAW)
    rows = []
    for j, (body, cases) in enumerate(draw):
        group = np.array([k for i, k in ids if i == j], int)
        if not len(group):
            continue
        rec = load(folder / f"shape{j:02d}.npz")
        check(rec, group, body, cases[group], False)
        q = rec["pose"].reshape(-1, STEPS, 3)
        gap = closest(np.repeat(cases[group], 4, axis=0), body, q).reshape(-1, 4)
        rows.extend(
            [j, int(k), *h.tolist(), *[round(v.item(), 8) for v in g]]
            for k, h, g in zip(group, rec["hold"], gap, strict=True)
        )
    j, k = JAM
    body, cases = draw[j]
    row = cases[k : k + 1]
    holds = {}
    holds["base"] = []
    for name, seed in zip(BASE, SEEDS, strict=True):
        rec = load(folder / name)
        require(int(rec["seed"]) == seed and int(rec["width"]) == int(name.split("_")[3]), name)
        budget = len(rec["best"]) + HOLD - 1
        holds["base"].extend(clean(rec, body, row, 1, budget))
    for horizon in HORIZONS:
        rec = load(folder / f"shorten{horizon:02d}.npz")
        holds[str(horizon)] = clean(rec, body, row, len(SEEDS), horizon + HOLD - 1)
    noise = load(folder / "noise.npz")
    require(int(noise["n"]) == N and np.array_equal(noise["std"], STDS), "Noise parameters")
    return dict(
        columns=[
            "pair",
            "task",
            *[f"hold_{w}" for w in (*WIDTHS, "local")],
            *[f"gap_{w}" for w in (*WIDTHS, "local")],
        ],
        branches=rows,
        corner=dict(
            pair=j,
            task=k,
            seeds=list(SEEDS),
            holds=holds,
            std=list(STDS),
            runs_per_path=N,
            noise=noise["records"].tolist(),
        ),
    )


def audit(info):
    ids = missing()
    table = np.asarray(info["branches"])
    require(table.shape == (len(ids), 10) and np.array_equal(table[:, :2], ids), "Missing case")
    holds, gap = table[:, 2:6], table[:, 6:]
    valid = (holds == -1) | ((holds >= HOLD) & (holds <= STEPS))
    require((valid & (holds == np.floor(holds))).all(), "Grade range")
    require(
        np.isfinite(gap).all() and (gap >= 0).all() and np.array_equal(gap <= 1, holds > 0),
        "Grade versus gap",
    )
    hit = holds > 0
    v = info["corner"]
    require((v["pair"], v["task"]) == JAM and v["seeds"] == list(SEEDS), "Corner")
    require(v["std"] == list(STDS) and v["runs_per_path"] == N, "Jitter settings")
    paths = []
    for key in ["base", *map(str, HORIZONS)]:
        limit = 69 if key == "base" else int(key) + HOLD - 1
        values = v["holds"][key]
        require(len(values) == len(SEEDS), "Missing lineage")
        for k, end in enumerate(values):
            require(end == -1 or HOLD <= end <= limit, "End outside budget")
            if end > 0:
                paths.append([0 if key == "base" else int(key), k, end])
    noise = np.asarray(v["noise"])
    require(
        noise.shape == (len(paths), 3 + len(STDS))
        and np.array_equal(noise[:, :3], paths)
        and noise.dtype.kind == "i"
        and ((noise[:, 3:] >= 0) & (noise[:, 3:] <= N)).all(),
        "Perturbation counts",
    )
    return dict(
        searched=len(ids),
        count=hit.sum(0).tolist(),
        new=table[hit.any(1), :2].astype(int).tolist(),
        shortest_corner=int(noise[:, 2].min()),
        noise_successes=noise[:, 3:].sum(0).tolist(),
        paths=len(paths),
        trials_per_std=len(paths) * N,
    )


def validate(root=None, out=None):
    if root is not None:
        files = read(MANIFEST)["files"]
        for path, rec in files.items():
            require(sha(root / Path(path).relative_to("results")) == rec["sha256"], path)
        data = export(root / "tempo-beam")
    else:
        data = read(OUTPUT)
    summary = audit(data)
    data["summary"] = summary
    if out:
        require(root is not None and not out.exists(), "Use a new export file and full records")
        out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    else:
        require(data == read(OUTPUT), "Changed beam results")
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--out", type=Path)
    validate(**vars(cli.parse_args()))
