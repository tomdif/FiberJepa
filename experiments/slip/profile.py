"""Summarize the paired perturbations independent of any newly trained models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.transfer.records import require, sha

from .collect import BATCH, FRICTION, NORMAL, STEPS
from .data import HELD, LEARN, ROOT, read_groups

REPORT = Path("benchmarks/slip/practice.json")


def perturbation(indices, folder=ROOT):
    contacts, effects = [], []
    for after, load, _, _, _ in read_groups(indices, folder):
        q = after[:, :, :, -1].astype(np.float64)
        ref = q[:, NORMAL : NORMAL + 1]
        displacement = np.linalg.norm(q[..., 2:4] - ref[..., 2:4], axis=-1)
        direction = (q[..., 4:] * ref[..., 4:]).sum(-1)
        spin = q[..., 5] * ref[..., 4] - q[..., 4] * ref[..., 5]
        angle = abs(np.degrees(np.arctan2(spin, direction)))
        n, _, t, wall = np.moveaxis(load.astype(np.float64), -1, 0)
        ratio = t / n.clip(1e-6)
        contacts.append(
            np.stack(
                [
                    n > 0,
                    wall > 0,
                    (ratio >= 0.95 * np.asarray(FRICTION)[None, :, None, None]) & (n > 0),
                ],
                -1,
            )
        )
        effects.append(np.stack([displacement, angle], -1))
    states = np.concatenate(contacts)
    diffs = np.concatenate(effects)

    def summarize(x):
        return dict(
            mean=float(x.mean()), median=float(np.median(x)), p90=float(np.quantile(x, 0.90))
        )

    out = {}
    for i, mu in enumerate(FRICTION):
        gap = diffs[:, i].reshape(-1, 2)
        tip, wall, saturated = states[:, i].sum((0, 1, 2)).tolist()
        out[str(mu)] = dict(
            attempts=len(gap),
            steps=len(gap) * STEPS,
            contact=tip,
            wall=wall,
            saturated=saturated,
            touched=int(states[:, i, ..., 0].any(-1).sum()),
            center_px=summarize(gap[:, 0]),
            angle_deg=summarize(gap[:, 1]),
            group_means=diffs[:, i].mean(1).round(8).tolist(),
        )
    return out


def validate(d):
    for name, ids in (("learn", LEARN), ("held", HELD)):
        t = d[name]
        require(list(t) == list(map(str, FRICTION)), "Friction order")
        for mu, row in t.items():
            require(row["attempts"] == len(ids) * BATCH, "Attempts")
            require(row["steps"] == row["attempts"] * STEPS, "Steps")
            require(0 < row["touched"] <= row["attempts"], "Contact episodes")
            require(0 <= row["saturated"] <= row["contact"] <= row["steps"], "Contact")
            require(0 <= row["wall"] <= row["steps"], "Wall")
            a = np.asarray(row["group_means"])
            require(a.shape == (len(ids), 2) and (a >= 0).all(), "Profile")
            require((float(mu) == 0.3) == (a.max() == 0), "Reference")
            for i, key in enumerate(("center_px", "angle_deg")):
                p = row[key]
                require(
                    abs(a[:, i].mean() - p["mean"]) < 1e-7 and 0 <= p["median"] <= p["p90"],
                    "Errors",
                )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--out", type=Path, default=REPORT)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.root:
        record = dict(
            index=sha(args.root / "index.json"),
            learn=perturbation(LEARN, args.root),
            held=perturbation(HELD, args.root),
        )
        validate(record)
        encoded = json.dumps(record, indent=2, allow_nan=False) + "\n"
        if args.write:
            args.out.parent.mkdir(exist_ok=True, parents=True)
            args.out.write_text(encoded)
        require(encoded == args.out.read_text(), "Changed perturbations")
    else:
        require(not args.write, "Specify --root")
        record = json.loads(args.out.read_text())
    validate(record)
    for mu, v in record["held"].items():
        print(
            mu,
            v["attempts"],
            v["touched"],
            v["contact"],
            v["saturated"],
            round(v["center_px"]["mean"], 3),
            round(v["angle_deg"]["mean"], 3),
        )


if __name__ == "__main__":
    main()
