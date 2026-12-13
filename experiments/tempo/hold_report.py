"""Trace every 30-command regression of the five-move grace policy."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from experiments.replication.design import errors
from experiments.transfer.records import require

from .development import inputs, load, pilot
from .extra_report import OUT

HERE = OUT / "grace"


def trace(root, tag="five"):
    with (HERE / "cases.csv").open() as f:
        pairs = [
            r
            for r in csv.DictReader(f)
            if r["policy"] == "five"
            and 0 < int(r["recovery"]) <= 30
            and not 0 < int(r["hold"]) <= 30
        ]
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "draw",
            "pair",
            "start",
            "after",
            "distance",
            "degrees",
            "inside",
            "streak",
            "estimate",
            "estimated_degrees",
            "next_brake",
            "next_x",
            "next_y",
        ]
    )
    for r in pairs:
        draw, j, i = [int(r[k]) for k in ("draw", "pair", "start")]
        d = load(root / pilot(draw, tag) / f"trial{j:02d}.npz")
        body, cases = inputs(draw)[j]
        dist, turn = errors(cases, body, d["pose"])
        z, g = d["observation"][i], d["goal"][i]
        pd = np.linalg.norm(z[:, 2:4] - g[2:4], axis=-1) * 512 / 224
        pa = np.abs(np.arctan2(z[:, 4] * g[5] - z[:, 5] * g[4], z[:, 4] * g[4] + z[:, 5] * g[5]))
        count = 0
        for t in range(1, 40):
            distance, angle = dist[i, t - 1], turn[i, t - 1]
            ok = distance <= 20 and angle <= np.pi / 9
            count = count + 1 if ok else 0
            writer.writerow(
                [
                    draw,
                    j,
                    i,
                    t,
                    round(float(distance), 4),
                    round(float(np.degrees(angle)), 4),
                    int(ok),
                    count,
                    round(float(pd[t]), 4),
                    round(float(np.degrees(pa[t])), 4),
                    int(d["brake"][i, t]),
                    *(round(float(a), 6) for a in d["actions"][i, t]),
                ]
            )
    return out.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results/tempo-grace"))
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    text = trace(args.root)
    out = HERE / "lost.csv"
    if args.write:
        with out.open("x") as f:
            f.write(text)
    else:
        require(text == out.read_text(), "Wrong losses")
    print("Traced", len(text.splitlines()) - 1, "pre-action observations")
