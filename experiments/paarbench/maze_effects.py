"""Exploratory paired comparisons, conditional on the four PAARBench maze settings."""

from __future__ import annotations

import argparse

import numpy as np

from .analyze_adapters import num, read, text, verify
from .maze_audit import (
    BASELINES,
    CONTROL,
    METHOD,
    OUT,
    PANELS,
    REPS,
    SEED,
    SHIFTS,
    events,
    paired,
)


def change(a, b):
    verify(a.shape == b.shape == (150,), "Matched set")
    rng = np.random.Generator(np.random.PCG64(SEED))
    ids = rng.integers(len(a), size=(REPS, len(a)))
    difference = (a > 0).astype(float) - (b > 0)
    means = difference[ids].mean(1)
    return dict(
        change_pp=num(100 * difference.mean()),
        ci95_pp=[num(q) for q in np.quantile(100 * means, [0.025, 0.975])],
        wins=int((difference > 0).sum()),
        losses=int((difference < 0).sum()),
        by_seed_net=difference.reshape(3, 50).astype(int).sum(-1).tolist(),
    )


def analysis():
    source = events((OUT / "reference.csv").read_text(), BASELINES)
    source.update(
        events((OUT / "first.csv").read_text(), (METHOD, CONTROL), read(OUT / "panels.json"))
    )
    primary = read(OUT / "results.json")
    result = {}
    for other in (*BASELINES, CONTROL):
        both = {}
        for name in PANELS:
            if name not in source[other]:
                continue
            ref = primary["settings"][name][other]
            row = change(source[METHOD][name], source[other][name])
            verify(
                row["change_pp"] == ref["transport_minus_pp"]
                and row["wins"] == ref["transport_only"]
                and row["losses"] == ref["other_only"],
                "Different comparison",
            )
            both[name] = row
        combined = [np.stack([source[tag][s] for s in SHIFTS]) for tag in (METHOD, other)]
        gains = (combined[0] > 0).astype(int) - (combined[1] > 0)
        summary = paired(*combined)
        if other == CONTROL:
            verify(summary == primary["transport_minus_off"], "Primary difference")
        counts = np.bincount(gains.sum(0) + 2, minlength=5)
        result[other] = dict(
            settings=both,
            shifts=summary,
            counts_by_paired_net={str(i - 2): int(n) for i, n in enumerate(counts)},
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    data = analysis()
    file = OUT / "paired.json"
    if args.write:
        with file.open("x") as f:
            f.write(text(data))
    verify(file.read_text() == text(data), "Paired estimates")
    for k, row in data.items():
        print(k, row["shifts"]["change_pp"], row["shifts"]["ci95_pp"], row["counts_by_paired_net"])
