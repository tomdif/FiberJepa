"""Paired optical controls and decisions under incomplete information."""

from __future__ import annotations

import argparse
import json
from unittest.mock import patch

import numpy as np

from fiberjepa import event_history
from fiberjepa import switch_readout as safe
from fiberjepa import switch_vision as optic

from . import (
    analysis,
    lights_fit,
    reference,
)
from . import event_fit as fit
from . import event_report as e
from . import precontact as early
from . import protocol as p

LOCK = reference.DIR / "ambiguity.json"
WINDOWS = {"diagnostic": (528, 1040), "blind": (1040, 2064)}
ROOT = fit.ROOT / "ambiguity"
READS = ("pair", "dominant")
BASE = ("single", "carry", "scan")


def spec():
    return dict(
        parent=early.verify(),
        windows={k: list(v) for k, v in WINDOWS.items()},
        rules=list(READS),
        timing=list(BASE),
        primary=["blind", "scan", "dominant", "pair"],
        code={
            k: p.digest(k)
            for k in ("experiments/packing/ambiguity.py", "fiberjepa/switch_readout.py")
        },
    )


def check():
    p.check(json.loads(LOCK.read_text()) == spec(), "Changed comparison")
    return p.digest(LOCK)


def file(which, read):
    return ROOT / (which + "_" + read + ".npz")


def create(which):
    first, last = WINDOWS[which]
    if which == "blind":
        check()
    old = optic.Sensor.votes

    def both(m, images):
        return np.concatenate([old(m, images), safe.votes(m, images)], axis=-1)

    # Each frame is rendered exactly once, then processed by both rules.
    data = early.data
    with (
        patch.object(data, "START", first),
        patch.object(data, "END", last),
        patch.object(optic.Sensor, "votes", both),
    ):
        all_fields = data.build(False)
        early.warm(all_fields, first, last)
    ROOT.mkdir(parents=True, exist_ok=True)
    for idx, rule in enumerate(READS):
        d = {
            k: (np.split(x, 2, axis=-1)[idx].copy() if k.endswith(("_votes", "_warm")) else x)
            for k, x in all_fields.items()
        }
        path = file(which, rule)
        if path.exists() or (idx == 0 and which == "diagnostic"):
            ref = path if path.exists() else early.ROOT / "fresh.npz"
            with np.load(ref, allow_pickle=False) as old_data:
                p.check(set(old_data) == set(d), "Schema mismatch")
                for k, v in d.items():
                    np.testing.assert_array_equal(v, old_data[k], err_msg=k)
        if not path.exists():
            with path.open("xb") as f:
                np.savez_compressed(f, **d)
        print("Saved", path, p.digest(path), flush=True)


def inputs(which, rule):
    first, last = WINDOWS[which]
    model = lights_fit.verify()[0]
    with (
        patch.object(early.data, "START", first),
        patch.object(early.data, "END", last),
        patch.object(early.data, "FULL", file(which, rule)),
    ):
        return tuple(early.extend(e.read(True, k, model)) for k in fit.RIGS)


def evidence(record, method):
    _, sensor, _, pred, groups, d = record
    x = d["votes"].copy()
    if method == "scan":
        start = np.array([g[0] for g in groups])
        _, ok = early.select(d["index"][start])
        x[start, 0] += (ok[..., None] * d["warm"]).sum(1)
    code, v = event_history.track(
        sensor, x, d["press"], fit.adjacent(d["index"]), "single" if method == "single" else "carry"
    )
    np.testing.assert_array_equal(code, pred[method])
    return v[:, 1]


def sensitivity(a, b, method):
    left, right = a[1], b[1]
    order = optic.correspondence(left.pose, right.pose)
    x, y = evidence(a, method), evidence(b, method)
    i, j = [
        np.concatenate(keys)
        for keys in zip(
            *[(u[: len(v)], v[: len(u)]) for u, v in zip(a[4], b[4], strict=True)], strict=True
        )
    ]
    answer = a[5]["truth"][i, 1] ^ b[5]["truth"][j, 1]
    plan, fixed, unique = safe.common_actions(left, right, x[i], y[j], order)
    plan, fixed = [v[:, a[2]] for v in (plan, fixed)]
    xok = e.outcomes(answer, plan)
    np.testing.assert_array_equal(plan, a[3][method][i, 1][:, a[2]] ^ b[3][method][j, 1][:, b[2]])
    decided = unique | fixed.any(-1)
    step = e.outcomes(answer, fixed)
    p.check(not (fixed & ~plan).any(), "Inconsistent completion")
    return dict(
        total=len(i),
        complete=int(unique.sum()),
        complete_correct=int(xok["exact"][unique].sum()),
        partial=int((~unique & decided).sum()),
        first_decisions=int(decided.sum()),
        first_correct=int(step["first"][decided].sum()),
        deferred=int((~decided).sum()),
        invalid_fixed=int((fixed & ~answer).any(-1).sum()),
        uncertain_right_answer=int(xok["exact"][~unique].sum()),
    )


def report(which, write=False):
    if which == "blind":
        check()
    out = dict(methods={}, sources={}, paired={}, timing={}, seed=e.SEED, draws=e.DRAWS)
    results = {}
    rows = []
    for rule in READS:
        a, b = inputs(which, rule)
        out["sources"][rule] = dict(
            hash=p.digest(file(which, rule)),
            rigs=[
                {
                    k: d[0][k]
                    for k in (
                        "events",
                        "episodes",
                        "wrong_contacts",
                        "frames",
                        "frames_added",
                        "digest",
                        "reused",
                    )
                }
                for d in (a, b)
            ],
        )
        if rule == READS[0]:
            ref = (a, b)
            if which == "diagnostic":
                with (
                    np.load(early.ROOT / "fresh.npz", allow_pickle=False) as previous,
                    np.load(file(which, rule), allow_pickle=False) as diagnostic,
                ):
                    for k in previous:
                        np.testing.assert_array_equal(previous[k], diagnostic[k])
        else:
            for old, new in zip(ref, (a, b), strict=True):
                p.check(set(old[-1]) == set(new[-1]), "Schema")
                for k, v in old[-1].items():
                    if k not in ("warm", "votes"):
                        np.testing.assert_array_equal(v, new[-1][k], err_msg=k)
        for mode in BASE:
            name = rule + "_" + mode
            raw, by_pair = e.combine(a, b, mode, "cross_camera", 1)
            results[name] = raw
            out["methods"][name] = dict(**e.metrics(raw), sensitivity=sensitivity(a, b, mode))
            for s in by_pair:
                for i, (answer, guess) in enumerate(zip(s["solution"], s["estimate"], strict=True)):
                    if guess != answer:
                        rows.append(
                            dict(
                                method=name,
                                pair=s["pair"],
                                contact=i + 1,
                                a=s["ids_a"][i],
                                b=s["ids_b"][i],
                                required=answer,
                                estimate=guess,
                            )
                        )
        out["timing"][rule] = e.compare(results[rule + "_scan"], results[rule + "_carry"])
    for mode in BASE:
        out["paired"][mode] = e.compare(results["dominant_" + mode], results["pair_" + mode])
    path = reference.DIR / ("ambiguity_" + which)
    analysis.save(path.with_suffix(".csv"), analysis.csv_text(rows), write)
    out["errors"] = p.digest(path.with_suffix(".csv"))
    analysis.save(path.with_suffix(".json"), out, write)
    print(
        which,
        {
            k: (
                v["exact"],
                v["total"],
                v["sensitivity"]["complete"],
                v["sensitivity"]["complete_correct"],
            )
            for k, v in out["methods"].items()
        },
        out["paired"]["scan"],
    )


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("command", choices=("render", "report", "lock"))
    q.add_argument("names", nargs="*")
    q.add_argument("--write", action="store_true")
    args = q.parse_args()
    if args.command == "lock":
        p.check(not file("blind", "pair").exists(), "Test visible")
        with LOCK.open("x") as f:
            json.dump(spec(), f, indent=2)
            f.write("\n")
        print(check())
    else:
        for name in args.names or WINDOWS:
            if args.command == "render":
                create(name)
            else:
                report(name, args.write)
