"""Locate optical errors relative to the first contact without looking ahead."""

from __future__ import annotations

import argparse

import numpy as np

from fiberjepa import event_history as history
from fiberjepa import switches

from . import analysis, lights_fit, reference
from . import event_report as report


def diagnose(stream):
    _, m, order, _, groups, d = stream
    same = report.fit.adjacent(d["index"])
    pred, v = history.track(m, d["votes"], d["press"], same)
    # Both arrays in the sensor's private, learned column order.
    expected = switches.parity(d["truth"][:, :, np.argsort(order)], m.flips)
    mismatch = expected != (v < 0)
    np.testing.assert_array_equal(mismatch.any(-1), (pred[..., order] != d["truth"]).any(-1))
    issues = []
    for pair, rows in enumerate(groups):
        for i, k in enumerate(rows):
            errors = mismatch[k, 1]
            if not errors.any():
                continue
            issues.append(
                dict(
                    pair=pair,
                    press=i + 1,
                    index=int(d["index"][k]),
                    lights=np.flatnonzero(errors).tolist(),
                    tied=int((v[k, 1, errors] == 0).sum()),
                    evidence=v[k, 1, errors].astype(int).tolist(),
                    plan_bits=int((pred[k, 1, order] != d["truth"][k, 1]).sum()),
                )
            )
    return issues


def run(write=False):
    report.source.verify()
    ref = lights_fit.verify()[0]
    out = {k: diagnose(report.read(True, k, ref)) for k in report.fit.RIGS}
    analysis.save(reference.DIR / "sensors_misses.json", out, write)
    for k, issues in out.items():
        print(
            k,
            len(issues),
            "misses by contact",
            np.bincount([x["press"] for x in issues]).tolist(),
            "lights",
            sum(len(x["lights"]) for x in issues),
            "tied",
            sum(x["tied"] for x in issues),
            "differences",
            sum(x["plan_bits"] for x in issues),
        )


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    run(**vars(q.parse_args()))
