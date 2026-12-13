"""Check one-step changes inferred from archived practice images.

Runs after collection and compares identical state-action pairs, even
for alternative controllers that would issue a different command.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.paarbench.paired import num
from experiments.paarbench.references import verify

from .segments import FOLDER, PILOT, SHAPES, N

VARIANTS = ("rim", "split", "across", "inertia")


def angle(origin, post):
    return np.arctan2(
        origin[..., 4] * post[..., 5] - origin[..., 5] * post[..., 4],
        origin[..., 4] * post[..., 4] + origin[..., 5] * post[..., 5],
    )


def measure(x, predicted):
    b = x[:, :-1, None]
    traveled = x[:, 1:, None]
    expected = predicted[:, :-1]
    moves = np.linalg.norm(traveled[..., 2:4] - b[..., 2:4], axis=-1)
    observed = angle(b, traveled)
    forecast = angle(b, expected)
    dx = np.linalg.norm(traveled[..., 2:4] - expected[..., 2:4], axis=-1)
    err = np.rad2deg(np.abs(angle(traveled, expected)))
    motion = ((moves > 1) | (np.abs(observed) > 0.04))[..., 0]
    result = {}
    for label, keep in [("all", np.ones_like(motion)), ("moving", motion)]:
        section = {}
        for i, variant in enumerate(VARIANTS):
            a = forecast[..., i][keep]
            truth = observed[..., 0][keep]
            denom = np.dot(a, a)
            section[variant] = dict(
                center_mae=num(dx[..., i][keep].mean()),
                yaw_mae_deg=num(err[..., i][keep].mean()),
                slope=num(np.dot(truth, a) / denom) if denom > 0 else None,
            )
        result[label] = dict(transitions=int(keep.sum()), metrics=section)
    return result


def run(root):
    n = PILOT * N
    collected = {}
    for policy in ("rim", "inertia"):
        with np.load(root / (policy + ".npz"), allow_pickle=False) as data:
            x, pred, labels = data["x"], data["pred"], data["label"]
        verify(x.shape == (2 * n, 100, 8) and np.isfinite(x).all(), "States")
        verify(pred.shape == (2 * n, 100, len(VARIANTS), 8) and np.isfinite(pred).all(), "Model")
        report = {}
        for j, shape in enumerate(SHAPES[:2]):
            take = slice(j * n, (j + 1) * n)
            report[shape] = dict(
                expected_labels=int((labels[take] == (4 if j == 0 else 6)).sum()),
                **measure(x[take], pred[take]),
            )
        collected[policy] = report
    return collected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("artifacts/turns"))
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    text = json.dumps(run(args.root), indent=2, sort_keys=True, allow_nan=False) + "\n"
    out = FOLDER / "forecast.json"
    if args.write:
        with out.open("x") as f:
            f.write(text)
    verify(text == out.read_text(), "Forecast analysis changed")
    print("Verified the matched one-step motion report.")
