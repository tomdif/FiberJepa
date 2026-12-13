"""Measure optical error on frozen practice streams. Physical labels enter only here."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.replication.rectify import Board
from experiments.transfer.design import planar
from experiments.transfer.records import read as load_json
from experiments.transfer.records import require, write
from fiber.contour.outline import read as outline

from .development import DRAW, inputs
from .fractional import sensor as make_sensor
from .timing_inputs import CASES, read, trial

REPORT = Path("benchmarks/tempo/fractional/vision.json")
FIELDS = ("finger_px", "center_px", "angle_deg", "relative_center_px", "relative_angle_deg")
MODES = ("baseline", "hard", "soft", "edge", "slopes", "lines", "compass", "blend", "trim")


def truth(body, cases, record):
    q = record["pose"][:, :-1].astype(float)
    com = q[..., :2] + planar(body.com, q[..., 2])
    previous = np.concatenate((record["pusher"][:, :-1], com, q[..., 2:]), -1)
    return np.concatenate((cases[:, 1:2], cases[:, :1], previous), 1).transpose(1, 0, 2)


def residual(estimate, reference):
    coords = (reference[..., :4] + 0.5) * (224.0 / 512.0) - 0.5
    p = np.linalg.norm(estimate[..., :2] - coords[..., :2], axis=-1)
    c = np.linalg.norm(estimate[..., 2:4] - coords[..., 2:4], axis=-1)
    de = reference[..., 4] - np.arctan2(estimate[..., 5], estimate[..., 4])

    def wrapped(x):
        return np.abs(np.degrees(np.arctan2(np.sin(x), np.cos(x))))

    # Use the error in the rotation needed to reach the visible goal.
    relative = wrapped(de[1:] - de[:1])
    error = (estimate[..., 2:4] - estimate[:1, ..., 2:4]) - (
        coords[..., 2:4] - coords[:1, ..., 2:4]
    )
    return np.stack(
        [p[1:], c[1:], wrapped(de[1:]), np.linalg.norm(error[1:], axis=-1), relative], -1
    )


def summary(values):
    v = values.reshape(-1, 5)
    table = {}
    for k, col in zip(
        FIELDS,
        v.T,
        strict=True,
    ):
        table[k] = [
            round(float(x), 5)
            for x in (col.mean(), np.median(col), np.quantile(col, 0.95), col.max())
        ]
    return dict(frames=len(v), measurements=table)


@torch.no_grad()
def measure(modes=MODES):
    torch.set_num_threads(2)
    pairs = inputs(DRAW)
    values = {k: [] for k in modes}
    for i in CASES:
        body, cases = pairs[i]
        frames, _ = read(i, source=True)
        with np.load(trial(i), allow_pickle=False) as f:
            ref = truth(body, cases, f)
            reference = f["observation"]
        board = Board(frames[0])
        require(board.ok.all(), "Unregistered image")
        images = [board(v) for v in frames]
        geometry = torch.from_numpy(outline(images[0].numpy()))
        for key in modes:
            sensor = make_sensor("cpu", key)
            sensor.calibrate(images[0], geometry)
            measured = torch.stack([sensor(im) for im in images]).numpy()
            if key == "baseline":
                discrepancy = np.max(np.abs(measured[1:].transpose(1, 0, 2) - reference))
                print("Maximum difference from recorded GPU sensor", i, discrepancy, flush=True)
            values[key].append(residual(measured, ref))
    return {
        k: dict(
            all=summary(np.concatenate(v)),
            pairs={str(i): summary(a) for i, a in zip(CASES, v, strict=True)},
        )
        for k, v in values.items()
    }


def audit(data):
    """Check row totals, summary bounds and pooled means using the stored precision."""
    require(set(data) == set(MODES), "sensor variants")
    for tag, rows in data.items():
        pairs = rows["pairs"]
        require(set(pairs) == {str(i) for i in CASES}, f"{tag} streams")
        for name, row in [("all", rows["all"]), *pairs.items()]:
            require(row["frames"] == 1000 * (len(CASES) if name == "all" else 1), "frame count")
            require(set(row["measurements"]) == set(FIELDS), "fields")
            for k, values in row["measurements"].items():
                require(np.isfinite(values).all() and len(values) == 4, f"{tag} {k}")
                mean, median, q95, maximum = values
                require(0 <= mean <= maximum and 0 <= median <= q95 <= maximum, "bounds")
        for k in FIELDS:
            a = np.array([r["measurements"][k] for r in pairs.values()])
            mean, median, q95, maximum = rows["all"]["measurements"][k]
            require(abs(a[:, 0].mean() - mean) <= 1.00001e-5, "pooled mean")
            require(a[:, 3].max() == maximum, "pooled max")
            for j, value in ((1, median), (2, q95)):
                require(a[:, j].min() - 1e-5 <= value <= a[:, j].max() + 1e-5, "pooled quantiles")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--generate", action="store_true")
    cli.add_argument("--out", type=Path, default=REPORT)
    args = cli.parse_args()
    if args.generate:
        results = measure()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write(args.out, results)
    data = load_json(args.out)
    audit(data)
    for name, row in data.items():
        print(name, [x[0] for x in row["all"]["measurements"].values()])
