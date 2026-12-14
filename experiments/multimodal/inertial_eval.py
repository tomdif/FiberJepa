"""Frozen phone/watch evaluation with and without exposure to phone motion.

Fit controls using the phone training people only. Never condition a model or
a control on a participant ID, absolute timestamp, activity or device identity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint

from . import evaluate, ridge, streams
from .download import digest
from .inertial_data import HISTORY, LETTERS
from .robot_data import ensure, store
from .train import setup

STRIDE = 16


def design(x):
    """An autoregression and a separate feature-based activity classifier."""
    ensure(x.shape[1:] == (HISTORY + 1, 6), "IMU window")
    # Current levels and a time-ordered basis for all preceding readings.
    dynamics = np.column_stack((x[:, -1], np.diff(x, axis=1).reshape(len(x), -1)))
    magnitudes = np.linalg.norm(x.reshape(len(x), HISTORY + 1, 2, 3), axis=-1)
    y = np.concatenate((x, magnitudes), -1)
    centered = y - y.mean(1, keepdims=True)
    spec = np.abs(np.fft.rfft(centered, axis=1))
    bands = [spec[:, i:j].mean(1) for i, j in ((1, 3), (3, 6), (6, 10), (10, 17), (17, 33))]
    features = np.column_stack(
        [
            y.mean(1),
            y.std(1),
            y.min(1),
            y.max(1),
            np.abs(np.diff(y, axis=1)).mean(1),
            *(np.mean(centered[:, :-k] * centered[:, k:], 1) for k in (1, 4, 8, 12, 16, 24, 32)),
            *bands,
        ]
    )
    return dynamics, features


def inputs(ds, rows):
    values = ds.data["state"].cpu().numpy()
    y = values[rows[:, None] + np.asarray(streams.HORIZONS)]
    w = values[rows[:, None] + np.arange(-HISTORY, 1)]
    labels = ds.data["label"].cpu().numpy()[rows]
    return w, y, labels


def controls(train):
    """Decimate the ordered list of training rows before fitting. No data-dependent selection."""
    rows = train.rows.cpu().numpy()[::STRIDE]
    dyn, acts, labels = [], [], []
    target = []
    for start in range(0, len(rows), 4096):
        w, y, label = inputs(train, rows[start : start + 4096])
        x, f = design(w)
        dyn.append(x)
        acts.append(f)
        labels.append(label)
        target.append((y - w[:, -1:]).reshape(len(w), -1))
    position = np.vstack(target)
    words = np.eye(len(LETTERS))[np.concatenate(labels)]
    data = {}
    for prefix, x, y in (("ar", dyn, position), ("class", acts, words)):
        parameters = ridge.solve(np.vstack(x).astype(np.float64), y.astype(np.float64))
        for tag, value in zip(("mean", "sd", "weight", "bias"), parameters, strict=True):
            data[prefix + "_" + tag] = value
    return data


def predict(params, x, name):
    m, s, w, b = [params[name + "_" + k] for k in ("mean", "sd", "weight", "bias")]
    return ((x - m) / s) @ w + b


def summary(data):
    people = np.unique(data["participant"])
    groups = [data["participant"] == p for p in people]
    result = {}
    for k, x in data.items():
        if k.endswith("_error"):
            result[k] = np.sqrt(
                np.mean([x[g].astype(float).mean(0) for g in groups], axis=0)
            ).tolist()
        if k.endswith("_prediction"):
            hit = x == data["label"]
            result[k] = float(np.mean([hit[g].mean() for g in groups]))
            result[k + "_macro"] = float(
                np.mean([hit[data["label"] == i].mean() for i in np.unique(data["label"])])
            )
    return result


def baseline(ds, params):
    rows = evaluate.choose(ds)
    x, y, words = inputs(ds, rows)
    dyn, features = design(x)
    z = predict(params, dyn, "ar").reshape(y.shape)
    pred = x[:, -1:] + z
    delta = x[:, -1:] - x[:, -2:-1]
    vel = x[:, -1:] + delta * np.array(streams.HORIZONS)[None, :, None]
    code = predict(params, features, "class")
    ep = ds.data["episode"].cpu().numpy()[rows]
    return dict(
        row=rows,
        cluster=ep,
        participant=ep // len(LETTERS),
        label=words,
        feature_prediction=code.argmax(1),
        ar_error=((pred - y) ** 2).mean(-1),
        persist_error=((x[:, -1:] - y) ** 2).mean(-1),
        velocity_error=((vel - y) ** 2).mean(-1),
    )


def forecast(model, ds, batch, rows):
    d, _ = evaluate.evaluate(model, ds, batch)
    ensure(np.array_equal(rows, d["row"]), "Different forecast origins")
    return dict(
        model_prediction=d["prediction"],
        model_error=d["all_state"],
        accel_prediction=d["acceleration_prediction"],
        gyro_prediction=d["rotation_prediction"],
        accel_error=d["acceleration_state"],
        gyro_error=d["rotation_state"],
    )


def run(a):
    setup(torch.device(a.device), 0)
    original = streams.load("wisdm", root=a.root, device="cpu", verify=not a.repacked)
    params = controls(original)
    file = a.output / "linear.npz"
    store(file, **params)
    ds = streams.load(
        "wisdm", a.split, root=a.root, device=a.device, stats=original.stats, verify=not a.repacked
    )
    readings = baseline(ds, params)
    for path in a.models:
        pack = load_checkpoint(path, device=a.device)
        trained = "wisdm" in pack.calibration
        if trained:
            ensure(
                pack.calibration["wisdm"].stats == original.stats
                and pack.info["training"]["wisdm"] == original.sha256,
                "Mismatched calibration",
            )
        data = {**readings, **forecast(pack.model, ds, a.batch, readings["row"])}
        dest = a.output / path.stem / (a.split + ".npz")
        store(dest, **data)
        record = dict(
            model=pack.info["sha256"],
            trained_on_phone=trained,
            data=ds.sha256,
            split=a.split,
            train=original.sha256,
            linear=digest(file),
            stride=STRIDE,
            sha256=digest(dest),
            batch=a.batch,
            windows=len(data["row"]),
            people=len(np.unique(data["participant"])),
            metrics=summary(data),
        )
        dest.with_suffix(".json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        print(path.stem, a.split, record["metrics"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--split", choices=("dev", "test", "watch"), default="dev")
    p.add_argument("--output", type=Path, default=Path("results/multimodal/inertial"))
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--repacked", action="store_true")
    run(p.parse_args())
