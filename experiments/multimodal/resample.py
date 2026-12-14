"""Repeat the missing-contact intervention on independent cart pairs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fiberjepa import instruments, kinematics, trajectory

from . import motor_report as report
from . import shear, tables
from .download import digest
from .robot_data import ensure

DEST = Path("results/multimodal/resample")
OUT = Path("benchmarks/multimodal/scores/motor/resample.json")
SIZE = 16384
SEEDS = {"familiar": 907311, "higher": 907312}
ORDER = ("absent", "layout", "measured")


def inputs(label):
    d = shear.generate(SIZE, SEEDS[label], label == "higher")
    n = 2 * SIZE
    x, f, u = (
        torch.from_numpy(d[k]).reshape(n, shear.HISTORY + shear.WINDOW + 1, -1)
        for k in ("state", "touch", "action")
    )
    h = shear.HISTORY
    return x[:, h], u[:, :h], u[:, h:-1], f[:, h], x[:, -1, 2]


@torch.inference_mode()
def evaluate(old, new, state, history, plan, touch):
    args = ("shear", state, history, plan)
    absent = old(*args).state
    layout = new(*args).state
    measured = new(*args, touch=touch).state
    torch.testing.assert_close(old(*args, touch=touch).state, measured, rtol=0, atol=0)
    return torch.stack([a[:, -1, 2] for a in (absent, layout, measured)]).numpy()


def run(path, label):
    ensure(not path.exists(), "Move previous results to a separate checkout")
    torch.set_num_threads(1)
    old = kinematics.load_system(trajectory.DEFAULT, sha256=trajectory.SHA256)
    new = instruments.System(old.world, old.motor, old.calibration).eval()
    *ctx, y = inputs(label)
    v = np.concatenate(
        [evaluate(old, new, *batch) for batch in zip(*(k.split(256) for k in ctx), strict=True)], 1
    )
    ensure(np.isfinite(v).all(), "Invalid prediction")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            cart=v,
            truth=y.numpy(),
            checkpoint=trajectory.SHA256.encode("ascii"),
            conditions=np.asarray(ORDER, dtype="S"),
            seed=SEEDS[label],
        )
    tmp.replace(path)
    print("Predicted", label, digest(path), flush=True)


def measures(v, y):
    ensure(v.shape == (3, len(y)) and y.ndim == 1 and len(y) % 2 == 0, "Incomplete pairs")
    ensure(np.isfinite(v).all() and np.isfinite(y).all(), "Non-finite prediction")
    err = (v.astype(float) - y.astype(float)) ** 2 * 1e6
    mse = err.reshape(3, -1, 2).mean(-1)
    effect = np.diff(v.astype(float).reshape(3, -1, 2), axis=-1)[:, :, 0]
    ref = np.diff(y.astype(float).reshape(-1, 2), axis=-1)[:, 0]
    return (1 + np.sign(effect * ref)) * 50, mse


def analyze(v, y, seed):
    credit, sq = measures(v, y)
    raw = np.vstack([credit, sq])
    point = raw.mean(1)
    draws = report.sample(raw, np.arange(len(y) // 2), seed, root=False)
    draws[3:] = np.sqrt(draws[3:])
    point[3:] = np.sqrt(point[3:])
    values = {}
    for i, k in enumerate(ORDER):
        values[k] = dict(
            correct=int((credit[i] == 100).sum()),
            ties=int((credit[i] == 50).sum()),
            incorrect=int((credit[i] == 0).sum()),
            accuracy_pct=report.interval(point[i], draws[i]),
            rmse_mm=report.interval(point[i + 3], draws[i + 3]),
        )
    deltas = {}
    for i, j in ((1, 0), (2, 1)):
        deltas[ORDER[i] + "_minus_" + ORDER[j]] = dict(
            pp=report.interval(point[i] - point[j], draws[i] - draws[j]),
            mm=report.interval(point[i + 3] - point[j + 3], draws[i + 3] - draws[j + 3]),
        )
    return dict(values=values, contrasts=deltas)


def summary(predict=False, write=False):
    record = dict(checkpoint=trajectory.SHA256, draws=report.DRAWS, pairs_per_range=SIZE, panels={})
    for label, seed in SEEDS.items():
        path = DEST / (label + ".npz")
        if predict:
            run(path, label)
        with np.load(path, allow_pickle=False) as d:
            np.testing.assert_array_equal(d["conditions"], np.asarray(ORDER, dtype="S"))
            ensure(
                d["checkpoint"].item() == trajectory.SHA256.encode("ascii")
                and d["seed"].item() == seed,
                "Different inputs",
            )
            np.testing.assert_array_equal(d["truth"], inputs(label)[-1].numpy())
            info = analyze(d["cart"], d["truth"], seed + 1000)
        record["panels"][label] = dict(sha256=digest(path), seed=seed, **info)
        print(label, info, flush=True)
    tables.setfile(OUT, record, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predict", action="store_true")
    p.add_argument("--write", action="store_true")
    summary(**vars(p.parse_args()))
