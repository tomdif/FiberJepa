"""Explain timing differences with the recorded ranges of motion and contact channel."""

from __future__ import annotations

import argparse

import numpy as np

from . import analysis, reference
from . import press_study as study
from . import protocol as p


def metrics(r):
    x = np.vstack((r["arm"], r["end"][:19]))
    down = -100 * np.diff(x[:, 14].astype(float))
    hits = r["when"] - 1
    p.check((r["stage"][hits] == 1).all(), "Contact outside press stage")
    x1 = x[1:]
    touch = x1[:, 18]
    p.check((touch >= 0).all() and (touch <= 1).all(), "Invalid contact reading")
    mark = r["stage"] == 1
    return dict(
        approach=int((r["stage"] == 0).sum()),
        press=int(mark.sum()),
        lift=int((r["stage"] == 2).sum()),
        switches=len(hits),
        down_mm=float(down[mark].mean()),
        command=-float(r["actions"][hits, 2].mean(dtype=np.float64)),
        event_mm=float(down[hits].mean()),
        contact=float(touch[hits].mean()),
        saturated=float((touch[hits] == 1).mean()),
        peak=float(touch.max()),
        excess=float((down[mark] > 13.8).mean()),
    )


def run(write=False):
    results = {}
    report = dict(
        protocol=study.verify(),
        draws=analysis.DRAWS,
        seed=analysis.SEED,
        means={},
        totals={},
        carry_minus_gain={},
    )
    for name in ("carry", "linear"):
        rows = [
            metrics(r)
            for t in range(1, 6)
            for g in p.GROUPS
            for r in study.unpack(study.read(name, g, t))
        ]
        data = {k: np.asarray([x[k] for x in rows]) for k in rows[0]}
        results[name] = data
        report["means"][name] = {k: round(float(x.mean()), 8) for k, x in data.items()}
        report["totals"][name] = {k: int(x.sum()) for k, x in data.items() if x.dtype.kind in "iu"}
    for k, v in results["carry"].items():
        report["carry_minus_gain"][k] = analysis.uncertainty(v - results["linear"][k], 80)
    analysis.save(reference.DIR / "press_motion.json", report, write)
    print(report["means"])


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    run(q.parse_args().write)
