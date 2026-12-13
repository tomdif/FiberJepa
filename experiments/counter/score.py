"""Offline grading of retry forecasts. No simulator, GPU or weights required.

The threshold is instantaneous position AND angle, not a sustained hold.
Distance is compared in 224-pixel units. Membership in the goal set uses
the unrounded simulated coordinates in board units.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.slip.collect import FRICTION, ROOT
from experiments.tempo.tournament import FOLDER, LANES
from experiments.transfer.design import ANGLE, POSITION
from experiments.transfer.records import read, require, sha

from .cache import SPLITS, TIMES, K, R
from .collect import DEST as SECTOR
from .data import PX
from .replay import ROOT as TRACES

BINS = ("neither", "witness_only", "option_only", "both")
STEPS = np.array(TIMES) - 1


def observed(a):
    return a[..., STEPS, 2:6].reshape(-1, R, K, 4).transpose(0, 2, 1, 3).astype(np.float64)


def identity(board):
    xy = (board[..., :2] + 0.5) * PX - 0.5
    a = board[..., 2:]
    return np.concatenate((xy, np.cos(a), np.sin(a)), -1)


def disparity(x, y):
    center = np.linalg.norm(x[..., :2] - y[..., :2], axis=-1)
    diff = x[..., 3] * y[..., 2] - x[..., 2] * y[..., 3]
    dot = x[..., 2] * y[..., 2] + x[..., 3] * y[..., 3]
    angle = np.abs(np.arctan2(diff, dot))
    return center, angle


def error(center, angle):
    return np.hypot(center, 24.5 * angle)


def distance(center, angle):
    return np.maximum(center / (POSITION * PX), angle / ANGLE)


def grade(board, goal):
    raw = board[..., 2] - goal[..., 2]
    angle = np.abs(np.arctan2(np.sin(raw), np.cos(raw)))
    center = np.linalg.norm(board[..., :2] - goal[..., :2], axis=-1)
    return (angle <= ANGLE) & (center <= POSITION)


def roster(ids, fields=SECTOR, folder=FOLDER, rgb=ROOT, grips=FRICTION):
    k = len(grips)
    steps = []
    labels = {item["id"]: item["sha256"] for item in read(fields / "index.json")}
    colors = {item["id"]: item["sha256"] for item in read(rgb / "index.json")}
    for j in ids:
        name = f"set{j:04d}.npz"
        require(sha(fields / name) == labels[j], "Physics labels")
        require(sha(rgb / name) == colors[j], "Vision labels")
        with (
            np.load(fields / name, allow_pickle=False) as v,
            np.load(folder / name, allow_pickle=False) as f,
            np.load(rgb / name, allow_pickle=False) as image,
        ):
            physical = (
                v["pose"][..., STEPS, :]
                .reshape(k * LANES, R, K, 3)
                .transpose(0, 2, 1, 3)
                .astype(float)
            )
            goals = v["goal"][:, 2:5].astype(float)
            goal = np.tile(goals[::R], (k, 1))[:, None, None]
            require(np.array_equal(np.repeat(goals[::R], R, axis=0), goals), "Unpaired goal")
            visual = observed(image["after"])
            impulse = v["impulse"][..., 0].astype(float).cumsum(-1)[..., STEPS]
            contact = impulse.reshape(k * LANES, R, K).transpose(0, 2, 1) > 0.01
            actions = f["action"].reshape(LANES, R, -1, 2)
            different = (actions[:, None] != actions[:, :, None]).any(-1)
            valid = np.logical_or.accumulate(different, -1)[..., STEPS].transpose(0, 3, 1, 2)
            valid = np.tile(valid, (k, 1, 1, 1))
            target = f["goal"][:, 2:6].astype(float)
            require(np.array_equal(target, target[::R].repeat(R, 0)), "Visual goal mismatch")
            destination = np.tile(target[::R], (k, 1))[:, None, None, None]
        steps.append(
            dict(
                truth=identity(physical),
                visual=visual,
                hit=grade(physical, goal),
                contact=contact,
                goal=destination,
                valid=valid,
                target=identity(goal),
            )
        )
    return {name: np.stack([s[name] for s in steps]) for name in steps[0]}


def read_result(directory, spec, check=True):
    keep = []
    for k, r in enumerate(read(directory / "index.json")):
        path = directory / f"block{k:03d}.npz"
        require(r["block"] == k and (not check or sha(path) == r["sha256"]), "Prediction digest")
        with np.load(path, allow_pickle=False) as f:
            mask = f["valid"]
            require(mask.dtype == np.bool_ and mask.sum() == r["count"], "Valid offsets")
            y = f["forecast"].astype(float)
            require(y.shape == (r["count"], 4) and np.isfinite(y).all(), "Predicted pose")
            require(np.allclose(np.linalg.norm(y[:, 2:], axis=1), 1, atol=1e-4), "Invalid phase")
            item = dict(valid=mask, forecast=y)
            for entry in ("mse", "gate"):
                if entry in f:
                    x = f[entry].astype(float)
                    require(len(x) == len(y) and np.isfinite(x).all(), "Auxiliary trace")
                    item[entry] = x
            keep.append(item)
    shape = spec["valid"].shape
    require(
        np.array_equal(np.concatenate([r["valid"] for r in keep]).reshape(shape), spec["valid"]),
        "Forecast order",
    )

    def expand(key):
        values = np.concatenate([r[key] for r in keep])
        full = np.zeros((*shape, *values.shape[1:]), dtype=float)
        full[spec["valid"]] = values
        return full

    return {k: expand(k) for k in keep[0] if k != "valid"}


def choose(score, valid):
    eligible = valid.any(-1)
    route = np.where(valid, score, np.inf).argmin(-1)
    return eligible, np.where(eligible, route, -1)


def select(values, option):
    picked = np.take_along_axis(
        np.broadcast_to(values[..., None, :], (*option.shape, R)), option[..., None], axis=-1
    )[..., 0]
    return np.where(option >= 0, picked, False if picked.dtype == bool else 0)


def summarize(spec, result):
    """One numerator or denominator per outline, grip and horizon."""
    valid = spec["valid"]
    y = result["forecast"]
    seen = spec["hit"]
    contact = spec["contact"]
    truth = spec["truth"][..., None, :, :]
    center, angle = disparity(y, truth)
    physical = error(center, angle)
    visible = error(*disparity(y, spec["visual"][..., None, :, :]))
    target = distance(*disparity(y, spec["goal"]))
    cost = distance(*disparity(spec["truth"], spec["target"]))
    eligible, best = choose(target, valid)
    oracle = (valid & seen[..., None, :]).any(-1)
    won = select(seen, best)
    missed = eligible & ~seen
    regret = select(cost, best) - np.where(
        eligible, np.where(valid, cost[..., None, :], np.inf).min(-1), 0
    )
    require(not (won & ~oracle).any() and (regret >= -1e-8).all(), "Impossible outcome")

    def group(x):
        y = x.reshape(len(x), -1, LANES, K, *x.shape[3:])
        return y.sum((2, *range(4, y.ndim)), dtype=np.float64)

    def sum_error(v):
        return group(np.where(valid, v, 0))

    records = dict(
        pairs=group(valid),
        visual=sum_error(visible),
        pose=sum_error(physical),
        xy=sum_error(center),
        degrees=sum_error(angle * 180 / np.pi),
        choices=group(eligible),
        possible=group(oracle),
        won=group(won),
        regret=group(regret),
        miss=group(missed),
        recoverable=group(oracle & missed),
        rescued=group(won & missed),
        expected=group((valid & seen[..., None, :]).sum(-1) / valid.sum(-1).clip(min=1)),
    )
    mask = contact[..., None, :].astype(int) * 2 + contact[..., :, None]
    for i, name in enumerate(BINS):
        v = valid & (mask == i)
        records["n_" + name] = group(v)
        records["err_" + name] = group(np.where(v, physical, 0))
    if "gate" in result:
        records["mse"] = sum_error(result["mse"])
        for k in range(3):
            records[f"gate{k}"] = sum_error(result["gate"][..., k])
    require(all(np.isfinite(v).all() for v in records.values()), "Non-finite grade")
    return records, best


def main(split, root, arms):
    spec = roster(SPLITS[split])
    source = root / split
    sensors = error(*disparity(spec["truth"], spec["visual"]))
    print("Sensor", np.round(sensors.mean((0, 1, 3)), 3), flush=True)
    for arm in arms or sorted(f.name for f in source.iterdir() if f.is_dir()):
        record, _ = summarize(spec, read_result(source / arm, spec))
        d = {k: v.sum((0, 1)) for k, v in record.items()}
        print(
            arm,
            "error",
            np.round(d["pose"] / d["pairs"], 3).tolist(),
            "hit",
            int(d["won"][-1]),
            "of",
            int(d["possible"][-1]),
            "rescued",
            int(d["rescued"][-1]),
            "of",
            int(d["recoverable"][-1]),
            "regret",
            round(d["regret"][-1] / d["choices"][-1], 4),
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=SPLITS)
    cli.add_argument("--root", type=Path, default=TRACES)
    cli.add_argument("--arms", nargs="+")
    main(**vars(cli.parse_args()))
