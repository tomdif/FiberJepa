"""Locate the largest Brisk and Gentle loads after seeing the main results."""

from __future__ import annotations

import argparse
import csv
from collections import Counter

import numpy as np

from . import analysis, press, reference
from . import contact_switch as study
from . import press_study as src
from . import protocol as p


def run(write=False):
    study.verify()
    table = reference.DIR / "contact_switch_results.csv"
    with table.open() as f:
        rows = list(csv.DictReader(f))
    counts = Counter()
    records = []
    for r in rows:
        m = r["method"]
        if m not in ("brisk", "gentle"):
            continue
        key = (r["boards"], m, int(r["group"]), int(r["task"]))
        counts[key[:2]] += 1
        if float(r["peak_n"]) <= 10:
            continue
        i = int(r["index"])
        d = study.read(*key)
        x = src.unpack(d)[i]
        with np.load(study.paths(*key)[2], allow_pickle=False) as f:
            load = np.split(f["force"], np.cumsum(d["length"])[:-1])[i]
        k, j = np.unravel_index(load.argmax(), load.shape)
        p.check(
            load[k, j] == float(r["peak_n"]) and int(r["reset"]) == x["seed"], "Different episode"
        )
        delta = k + 1 - x["when"]
        span = slice(max(k - 2, 0), min(k + 3, len(load)))
        records.append(
            dict(
                boards=r["boards"],
                method=m,
                group=key[2],
                task=key[3],
                index=i,
                reset=int(x["seed"]),
                channel=int(x["choice"][k]),
                command=int(k + 1),
                substep=int(j + 1),
                phase=press.PHASES[x["stage"][k]],
                commands_from_nearest_light_change=int(delta[np.abs(delta).argmin()]),
                peak_n=float(load[k, j]),
                trace_n=load[k].round(6).tolist(),
                first_command=int(span.start + 1),
                heights_mm=(x["arm"][span, 14].astype(float) * 100).round(6).tolist(),
                z_actions=x["actions"][span, 2].astype(float).round(6).tolist(),
                local_peaks_n=load[span].max(1).round(6).tolist(),
            )
        )
    p.check(set(counts.values()) == {400} and len(counts) == 4, "Coverage")
    analysis.save(
        reference.DIR / "contact_tail.json",
        dict(cutoff_n=10, rows=p.digest(table), events=records),
        write,
    )
    print(
        len(records),
        [(r["method"], r["phase"], r["channel"], round(r["peak_n"], 3)) for r in records],
    )


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    run(q.parse_args().write)
