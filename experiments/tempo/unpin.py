"""Replay the wedged development case. Save numeric tracks for a diagram.

The two search paths are hindsight demonstrations and the third is a
separate image controller. Never import this module from a policy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.transfer.design import planar
from experiments.transfer.records import require

from .development import CANDIDATE, DRAW, inputs, load, pilot
from .statistics import grade
from .wedge import JAM

FOLDER = Path("benchmarks/tempo/boundary")


def tracking(body, start, points, pose):
    corners = planar(body.corners, pose[:, None, 2]) + pose[:, None, :2]
    margin = np.minimum(corners - 7.0, 504.0 - corners).min(1)
    centered = planar(body.com, pose[:, 2]) + pose[:, :2]
    full = np.column_stack((points, centered, pose[:, 2], margin))
    bounds = planar(body.corners - body.com, start[4]) + start[2:4]
    initial = np.r_[start, np.minimum(bounds - 7.0, 504.0 - bounds).min(0)]
    return np.vstack([initial, full]).round(5)


def generate(root, out):
    from experiments.transfer.scene import Simulator

    j, k = JAM
    body, tasks = inputs(DRAW)[j]
    sim = Simulator(body, 1, "cuda")
    row = tasks[k : k + 1]
    pg = pilot(DRAW, CANDIDATE)
    records = [
        ("resume", root / "tempo-recovery/resume" / pg / f"trial{j:02d}.npz", k),
        ("recovery", root / "tempo-escape/ridge16" / pg / f"trial{j:02d}.npz", k),
        ("search", root / "tempo-beam/shorten30.npz", 3),
        ("alternate", root / "tempo-beam/shorten31.npz", 0),
    ]
    result = dict(
        pair=j,
        task=k,
        goal=row[0, 1, 2:].astype(float).tolist(),
        boxes=body.boxes.tolist(),
        com=body.com.tolist(),
        tracks={},
    )
    for name, path, idx in records:
        data = load(path)
        pose = data["pose"][idx]
        p, v, q = sim.scene(row[:, 0])
        points = []
        for step, u in enumerate(data["actions"][idx]):
            p, v, q = sim.step(p, v, q, torch.tensor(u[None], device="cuda"))
            require(np.array_equal(q.cpu().numpy()[0], pose[step]), "Pose mismatch")
            points.append(p.cpu().numpy()[0])
        if "pusher" in data:
            require(np.array_equal(points, data["pusher"][idx]), "Pusher mismatch")
        first, end = grade(row, body, pose[None])
        require(data["hold"][idx] == end[0], "Grade mismatch")
        states = tracking(body, row[0, 0], points, pose)
        result["tracks"][name] = dict(first=int(first[0]), hold=int(end[0]), frames=states.tolist())
        print(name, int(end[0]), states[:, 5:].min())
        if name == "search":
            print(states[:22].round(2))
    text = json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    if out is None:
        require((FOLDER / "corner.json").read_text() == text, "Changed replay")
    else:
        with out.open("x") as stream:
            stream.write(text)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results"))
    cli.add_argument("--out", type=Path)
    generate(**vars(cli.parse_args()))
