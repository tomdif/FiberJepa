"""Logged setpoints versus passive motion in the CRIA real contact data.

Use identical evaluation origins. One regression sees measurements plus two
PAST setpoints only. The conditional ridge with the full plan is in ridge.py.
The setpoint copy uses the last translation command before each forecast.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import evaluate, ridge, streams
from .download import digest
from .robot_data import ensure, store

PARTS = ("state", "touch")
SPLITS = ("dev", "test", "novel_contact")


def fit(x, rows):
    a = ridge.design(x, rows, 0)
    target = np.column_stack([x[k][rows + h] - x[k][rows] for h in streams.HORIZONS for k in PARTS])
    mu, s, w, b = ridge.solve(a, target.astype(float))
    return dict(mean=mu, scale=s, weight=w, intercept=b)


def score(params, x, r, norm):
    dim = x["state"].shape[-1]
    mean, scale = np.asarray(norm["state"])[:, :3]
    z = (ridge.design(x, r, 0) - params["mean"]) / params["scale"]
    delta = (z @ params["weight"] + params["intercept"]).reshape(len(r), len(streams.HORIZONS), -1)
    g = r[:, None] + np.asarray(streams.HORIZONS)[None]
    y = x["state"][g]
    dy = x["state"][r, None] + delta[:, :, :dim] - y
    df = x["touch"][r, None] + delta[:, :, dim:] - x["touch"][g]
    # The recorded u[t] is the desired pose at the command boundary.
    native = y[:, :, :3] * scale + mean

    def centimeters(error):
        return 100 * np.linalg.norm(error, axis=-1)

    latest = centimeters(x["action"][g - 1, :3] - native)
    previous = centimeters(x["action"][r - 1, None, :3] - native)
    passive = centimeters(dy[:, :, :3] * scale)
    return dict(
        row=r,
        cluster=x["episode"][r],
        passive_state=np.mean(dy**2, axis=-1),
        passive_touch=np.mean(df**2, axis=-1),
        passive_cm=passive[:, -1],
        setpoint_cm=latest[:, -1],
        last_command_cm=previous[:, -1],
        passive_by_horizon=passive,
        setpoint_by_horizon=latest,
        last_command_by_horizon=previous,
    )


def run(a):
    train, rows, norm, sha = ridge.read("cria", "train", a.root)
    params = fit(train, rows)
    file = a.output / "passive.npz"
    store(file, **params)
    del train
    for split in a.split:
        x, r, _, source = ridge.read("cria", split, a.root, norm)
        data = score(params, x, r, norm)
        ensure(all(np.isfinite(v).all() for v in data.values()), "Nonfinite control")
        dest = a.output / (split + ".npz")
        store(dest, **data)
        report = dict(
            train=sha,
            data=source,
            split=split,
            sha256=digest(dest),
            params=digest(file),
            train_rows=len(rows),
            count=sum(v.size for v in params.values()),
            examples=len(r),
            episodes=len(np.unique(data["cluster"])),
            alpha=ridge.ALPHA,
            metrics=evaluate.public_metrics(data),
        )
        dest.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(split, report["metrics"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=streams.DEFAULT)
    parser.add_argument("--output", type=Path, default=Path("results/multimodal/contact"))
    parser.add_argument("--split", nargs="+", choices=SPLITS, default=["dev"])
    run(parser.parse_args())
