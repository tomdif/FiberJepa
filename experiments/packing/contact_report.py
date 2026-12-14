"""Check image, action and load records for the paired contact experiment."""

from __future__ import annotations

import argparse
import json

import numpy as np

from fiberjepa import switch_vision as optical

from . import analysis as stats
from . import contact_switch as study
from . import event_fit as fit
from . import lights_fit, press_force, press_report, reference
from . import press_study as src
from . import protocol as p

COMPARE = (
    ("brisk", "carry"),
    ("brisk", "brisk_gain"),
    ("brisk", "gentle"),
    ("gentle", "carry"),
    ("gentle", "gentle_gain"),
    ("carry", "linear"),
    ("brisk_gain", "linear"),
    ("gentle_gain", "linear"),
    ("brisk_gain", "gentle_gain"),
)
LOADS = ("peak_n", "impulse_ns", "contact_ms", "event_peak_n", "last_n")


def sensors():
    state = lights_fit.verify()[0]
    a, b = (fit.load(k)[0] for k in fit.RIGS)
    order_a, order_b = (optical.correspondence(state["pose"], m.pose[:, :3]) for m in (a, b))
    np.testing.assert_array_equal(optical.correspondence(a.pose, b.pose)[order_a], order_b)
    return a, b, order_a, order_b


def episodes(key, readings):
    kind, m, g, t = key
    d = study.read(*key)
    _, h, a, r, j = study.paths(*key)
    p.check(
        json.loads(r.read_text()) == dict(src.stamp(d, h), force=p.digest(a)), "Missing load replay"
    )
    p.check(json.loads(j.read_text()) == src.stamp(d, h, True), "Missing proposal audit")
    with np.load(a, allow_pickle=False) as f:
        forces = f["force"]
    p.check(forces.shape == (int(d["length"].sum()), press_force.STEPS), "Incomplete loads")
    rows = []
    for i, (x, f) in enumerate(
        zip(src.unpack(d), np.split(forces, np.cumsum(d["length"])[:-1]), strict=True)
    ):
        row = press_report.score_episode(x, m, g, t, i, readings)
        p.check(row["minimum"] == study.COSTS[t - 1], "Wrong stratum")
        x0 = lights_fit.switches(x["initial"])[0]
        rows.append(
            dict(
                boards=kind,
                **row,
                arm=p.key(x["initial"][:19]),
                pattern=p.key(x0, x["goal"]),
                **press_force.summarize(f, x["when"]),
            )
        )
    return rows, [p.digest(k) for k in (h, r, j)]


def summary(rows):
    result = press_report.scores(rows)
    for field in LOADS:
        a = np.array([r[field] for r in rows], dtype=np.float64)
        idx = int(a.argmax())
        result[field] = dict(
            mean=float(a.mean()),
            median=float(np.median(a)),
            p95=float(np.quantile(a, 0.95)),
            maximum=float(a[idx]),
            worst_reset=rows[idx]["reset"],
        )
    return result


def paired(before, other):
    """Signed paired difference of the named left arm minus the right."""
    for column in (
        "group",
        "task",
        "index",
        "reset",
        "start",
        "observations",
        "arm",
        "minimum",
        "pattern",
        "start_error",
        "goal_error",
        "initial_plan_error",
    ):
        p.check([x[column] for x in before] == [x[column] for x in other], "Mismatch " + column)
    result = {}
    for field in ("solved", "commands", "peak_n", "impulse_ns", "misses", "shortest", "contact_ms"):
        a = np.asarray(
            [l[field] - r[field] for l, r in zip(before, other, strict=True)], dtype=np.float64
        )
        label = field
        if field in ("solved", "shortest"):
            a *= 100
            label = "success_points" if field == "solved" else "shortest_points"
        result[label] = dict(
            **stats.uncertainty(a, 80), positive=int((a > 0).sum()), negative=int((a < 0).sum())
        )
    return result


def report(write=False):
    out = dict(lock=study.verify(), draws=stats.DRAWS, seed=stats.SEED, results={}, receipts={})
    readings = sensors()
    all_rows = []
    earlier = None
    for kind in study.KINDS:
        table = {m: [] for m in study.METHODS}
        receipts = out["receipts"][kind] = {m: [] for m in study.METHODS}
        for t in range(1, 6):
            for g in p.GROUPS:
                for m in study.METHODS:
                    rows, digests = episodes((kind, m, g, t), readings)
                    table[m].extend(rows)
                    receipts[m].append(digests)
        data = out["results"][kind] = dict(models={}, contrasts={})
        current = [(r["arm"], r["reset"], r["minimum"]) for r in table["carry"]]
        if earlier is not None:
            p.check(current == earlier, "Different arm resets")
        earlier = current
        for m, rows in table.items():
            patterns = len({r["pattern"] for r in rows})
            p.check(
                len({r["start"] for r in rows}) == len(rows) == 400
                and len(receipts[m]) == 40
                and patterns == (400 if kind == "random" else 5),
                "Coverage",
            )
            x = summary(rows)
            data["models"][m] = dict(
                all=x, tasks=[summary(rows[i : i + 80]) for i in range(0, 400, 80)]
            )
            print(
                kind,
                m,
                x["solved"],
                x["shortest"],
                x["commands"],
                x["misses"],
                *(round(x["peak_n"][f], 4) for f in ("mean", "p95", "maximum")),
                flush=True,
            )
            all_rows.extend(rows)
        for left, right in COMPARE:
            data["contrasts"][left + "_minus_" + right] = paired(table[left], table[right])
    primary = out["results"]["random"]["contrasts"]["brisk_minus_carry"]
    out["primary"] = {k: primary[k] for k in ("success_points", "peak_n", "commands")}
    path = reference.DIR / "contact_switch_results"
    stats.save(path.with_suffix(".csv"), stats.csv_text(all_rows), write)
    out["trials"] = p.digest(path.with_suffix(".csv"))
    stats.save(path.with_suffix(".json"), out, write)
    print(out["primary"])


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    report(q.parse_args().write)
