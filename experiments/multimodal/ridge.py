"""A per-source linear dynamics control with the same numerical measurement history.

No camera data, task labels, future sensor values, test statistics or simulator
parameters enter these regressions. A distinct specialist is allowed for every
source and horizon. Each fits standardized *changes* around the measured state.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import evaluate, streams
from .download import digest
from .robot_data import ensure, store, valid_rows

ALPHA = 1e-3


def read(name, split, root, stats=None, verify=True):
    path = root / name / (split + ".npz")
    spec = json.loads((path.parent / "index.json").read_text())[split]
    ensure(digest(path) == spec["sha256"], "Corrupt input")
    if verify:
        ensure(
            spec == json.loads((streams.DATA / name / "index.json").read_text())[split],
            "Wrong partition",
        )
    with np.load(path, allow_pickle=False) as f:
        x = {k: f[k] for k in ("episode", "step", "state", "action", "touch") if k in f.files}
    ensure((split == "train") == (stats is None), "Training statistics only")
    stats = streams.moments(x) if stats is None else stats
    streams.normalize(x, stats)
    rows = valid_rows(x["episode"], x["step"])
    ensure(len(rows) == spec["windows"], "Window count")
    if split != "train":
        ds = SimpleNamespace(
            name=name, rows=torch.from_numpy(rows), data={"episode": torch.from_numpy(x["episode"])}
        )
        rows = evaluate.choose(ds)
    return x, rows, stats, spec["sha256"]


def design(x, rows, h):
    data = []
    for k in ("state", "touch"):
        if k not in x:
            continue
        hist = x[k][rows[:, None] + np.arange(-2, 1)]
        data.extend([hist[:, -1], np.diff(hist, axis=1).reshape(len(rows), -1)])
    if "action" in x:
        cmds = x["action"][rows[:, None] + np.arange(-2, h)]
        data.append(cmds.reshape(len(rows), -1))
    return np.column_stack(data).astype(np.float64)


def solve(a, b):
    mu = a.mean(0)
    scale = a.std(0).clip(min=1e-6)
    z = (a - mu) / scale
    bias = b.mean(0)
    w = np.linalg.solve(z.T @ z + len(z) * ALPHA * np.eye(z.shape[1]), z.T @ (b - bias))
    return mu, scale, w, bias


def run(name, split, root, output, repacked):
    train, rows, stats, source = read(name, "train", root, verify=not repacked)
    x, r, _, src = read(name, split, root, stats, not repacked)
    labels = [k for k in ("state", "touch") if k in train]
    data = {"row": r, "cluster": x["episode"][r] // (2 if name == "shear" else 1)}
    out = {k: [] for k in labels}
    params = {}
    for h in streams.HORIZONS:
        a = design(train, rows, h)
        b = np.column_stack([train[k][rows + h] - train[k][rows] for k in labels]).astype(
            np.float64
        )
        mu, scale, w, bias = solve(a, b)
        for k, value in zip(
            ("mean", "scale", "weight", "intercept"), (mu, scale, w, bias), strict=True
        ):
            params[f"h{h}_{k}"] = value
        delta = (design(x, r, h) - mu) / scale @ w + bias
        j = 0
        for k in labels:
            c = x[k].shape[-1]
            value = x[k][r] + delta[:, j : j + c]
            error = value - x[k][r + h]
            out[k].append((error**2).mean(-1))
            if h == 8 and k == "state" and name in ("droid", "cria", "soundact"):
                data["linear_cm"] = np.linalg.norm(
                    error[:, :3] * np.asarray(stats[k][1])[:3] * 100, axis=1
                )
            if h == 8 and k == "state" and name == "shear":
                data["linear_cart"] = error[:, 2] * stats[k][1][2] * 1000
                data["linear_position"] = value[:, 2]
                data["cart_truth"] = x[k][r + h, 2] * stats[k][1][2] * 1000
            j += c
        del a, b
    for k, v in out.items():
        data["linear_" + k] = np.column_stack(v)
    metrics = evaluate.public_metrics(data)
    path = output / split / (name + ".npz")
    store(path, **data, **params)
    report = dict(
        train=source,
        source=src,
        sha256=digest(path),
        alpha=ALPHA,
        split=split,
        count=sum(v.size for v in params.values()),
        samples=len(r),
        metrics=metrics,
    )
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        name,
        split,
        {k: round(v[-1] if isinstance(v, list) else v, 5) for k, v in metrics.items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domains", nargs="+", choices=streams.ROBOT, default=streams.ROBOT)
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--output", type=Path, default=Path("results/multimodal/ridge"))
    p.add_argument("--split", choices=("dev", "test", "extra"), default="dev")
    p.add_argument("--repacked", action="store_true")
    a = p.parse_args()
    if a.split == "extra":
        for split, name in evaluate.SETS.items():
            if name in a.domains and name in streams.ROBOT:
                run(name, split, a.root, a.output, a.repacked)
    else:
        for name in a.domains:
            run(name, a.split, a.root, a.output, a.repacked)
