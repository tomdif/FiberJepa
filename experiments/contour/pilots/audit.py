"""Regrade the exploratory trials and verify their separation from the fresh sample."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.contour.design import DEV, ROOT, load
from experiments.replication.analyze import regrade
from experiments.replication.design import COUNT, generate
from experiments.transfer.design import STEPS, Body
from experiments.transfer.records import require


def audit(archive=None):
    load()
    sampling = {seed: generate(seed, n) for seed, n in DEV}
    with (ROOT / "pilots.csv").open() as f:
        rows = list(csv.DictReader(f))
    names = set()
    for row in rows:
        draw, n, solved = (int(row[k]) for k in ("draw", "trials", "solved"))
        settings, cases = sampling[draw]
        require(
            0 <= solved <= n <= len(cases) * COUNT and n % COUNT == 0, "Invalid development panel"
        )
        code = row["arm"].replace("/", "-").replace(":", "-")
        name = f"{draw}_{code}_s{row['fit']}"
        require(name not in names, "Duplicate pilot")
        names.add(name)
        if archive is None:
            continue
        total = 0
        for j in range(n // COUNT):
            with np.load(archive / name / f"trial{j:02d}.npz", allow_pickle=False) as trial:
                entry, hit = regrade(cases[j], Body(**settings[j]["body"]), trial["pose"])
                require(
                    np.array_equal(entry, trial["first"]) and np.array_equal(hit, trial["hold"]),
                    name,
                )
                a = trial["actions"]
                require(a.shape == (COUNT, STEPS, 2) and np.abs(a).max() <= 1, name)
                require(int((hit > 0).sum()) == int(trial["solved"]), name)
                total += int((hit > 0).sum())
        require(total == solved, name)
    attempts = sum(int(r["trials"]) for r in rows)
    require(attempts == 54880 and len(rows) == 76, "Missing development results")
    if archive is not None:
        require({p.name for p in archive.iterdir() if p.is_dir()} == names, "Unexpected pilot set")
    print(
        "Regraded" if archive is not None else "Indexed",
        len(rows),
        "pilots and",
        attempts,
        "attempts",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path)
    audit(parser.parse_args().traces)
