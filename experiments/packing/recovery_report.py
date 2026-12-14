"""Check all pairs, actual displacements, recovery times and replay receipts."""

from __future__ import annotations

import argparse
import json
from math import sqrt
from statistics import NormalDist

import numpy as np

from . import analysis as stats
from . import protocol as p
from . import recovery as src
from . import reference, trial


def wilson(k, n):
    p.check(0 <= k <= n and n > 0, "Unknown count")
    z = NormalDist().inv_cdf(0.975)
    v = k / n
    r = z * sqrt(v * (1 - v) / n + z * z / (4 * n * n))
    c = v + z * z / (2 * n)
    return [round(100 * (c + a * r) / (1 + z * z / n), 7) for a in (-1, 1)]


def record(m, g, t, d, parent):
    paths = trial.split_arrays(d, "distance", "executed")
    rows = []
    for i, trace in enumerate(paths):
        j = int(d["chosen"][i])
        a, b = d["start"][i, j], d["post"][i, j]
        target = d["target"][i, j]
        inside = trace <= src.INSIDE
        found = np.flatnonzero(inside)
        first = int(found[0] + 1) if len(found) else None
        final = int(inside[-1])
        solved = int(d["solved"][i])
        before = int(d["before"][i, j])
        after = int(d["after"][i, j])
        valid = int(before and not after)
        row = dict(
            arm=m,
            task=t,
            group=g,
            index=i,
            seed=int(d["seed"][i]),
            chosen=j,
            placed=before,
            after=after,
            verified=valid,
            same_slot=int(np.linalg.norm(target - d["listed"][i, j]) < 1e-7),
            started_mm=round(float(1000 * np.linalg.norm(a - target)), 6),
            disturbed_mm=round(float(1000 * np.linalg.norm(b - target)), 6),
            horizontal_mm=round(float(1000 * np.linalg.norm(a[:2] - b[:2])), 6),
            displacement_mm=round(float(1000 * np.linalg.norm(a - b)), 6),
            reentered=int(len(found) > 0),
            first_return=first,
            placed_at_end=final,
            lost_after_return=int(bool(len(found)) and not inside[first - 1 :].all()),
            last_mm=round(float(trace[-1] * 1000), 6),
            solved=solved,
            post_commands=len(trace),
            commands=src.START + len(trace),
            unperturbed=int(parent["length"][i]),
            displacement_key=p.key(d["pre"][i], d["post"][i], d["shifted"][i], d["chosen"][i]),
        )
        rows.append(row)
    return rows


def summary(x):
    return (
        dict(
            mean=round(float(np.mean(x)), 5),
            minimum=float(min(x)),
            median=float(np.median(x)),
            maximum=float(max(x)),
            count=len(x),
        )
        if len(x)
        else None
    )


def totals(rows):
    if not rows:
        return {"n": 0}
    counts = {
        k: sum(r[k] for r in rows)
        for k in (
            "placed",
            "after",
            "verified",
            "same_slot",
            "solved",
            "commands",
            "placed_at_end",
            "reentered",
            "lost_after_return",
        )
    }
    return dict(
        n=len(rows),
        **counts,
        wilson_pct=wilson(counts["solved"], len(rows)),
        horizontal_mm=summary([r["horizontal_mm"] for r in rows]),
        displacement_mm=summary([r["displacement_mm"] for r in rows]),
        first_return=summary([r["first_return"] for r in rows if r["reentered"]]),
        post_success=summary([r["post_commands"] for r in rows if r["solved"]]),
        post_all=summary([r["post_commands"] for r in rows]),
    )


def compare(rows):
    ref = rows["joint"]
    out = dict(
        extra_vs_unperturbed=stats.uncertainty([r["commands"] - r["unperturbed"] for r in ref], 80)
    )
    for arm in ("tape", "numeric"):
        pairs = list(zip(ref, rows[arm], strict=True))
        p.check(
            all(
                (r["seed"], r["displacement_key"]) == (s["seed"], s["displacement_key"])
                for r, s in pairs
            ),
            "Unpaired poke",
        )
        out[arm] = dict(
            joint_minus_control_pp=stats.uncertainty(
                [100 * (r["solved"] - s["solved"]) for r, s in pairs], 80
            ),
            saved_by_joint=stats.uncertainty([s["commands"] - r["commands"] for r, s in pairs], 80),
        )
    return out


def report(write=False):
    src.verify()
    result = dict(
        lock=p.digest(src.LOCK),
        draws=stats.DRAWS,
        seed=stats.SEED,
        arms={},
        audit={m: [] for m in src.ARMS},
    )
    rows = {m: [] for m in src.ARMS}
    for t in range(1, 6):
        for g in p.GROUPS:
            original = src.key(g, t)
            parent, h = src.source.read(original)
            _, a, r = src.source.paths(*original)
            p.check(
                parent["solved"].all()
                and json.loads(r.read_text()) == src.source.base.stamp(parent, a),
                "Baseline",
            )
            first = None
            for m in src.ARMS:
                d = src.read(m, g, t, parent, h)
                _, rec, audit = src.paths(m, g, t)
                p.check(json.loads(audit.read_text()) == src.stamp(d, rec), "Replay")
                result["audit"][m].append(p.digest(audit))
                if first is None:
                    first = d
                for k in ("seed", "pre", "start", "listed", "target", "before"):
                    np.testing.assert_array_equal(first[k], d[k], err_msg=k)
                if m != "demo":
                    for k in ("chosen", "post", "after", "shifted"):
                        np.testing.assert_array_equal(first[k], d[k], err_msg=k)
                rows[m] += record(m, g, t, d, parent)
    for m, data in rows.items():
        p.check(len(data) == len(set(r["seed"] for r in data)) == 400, "Coverage")
        result["arms"][m] = dict(
            all=totals(data),
            actually_displaced=totals([r for r in data if r["verified"]]),
            tasks={str(t): totals([r for r in data if r["task"] == t]) for t in range(1, 6)},
        )
        print(
            m,
            *(
                result["arms"][m]["all"][k]
                for k in ("verified", "reentered", "placed_at_end", "solved", "commands")
            ),
        )
    result["contrasts"] = compare(rows)
    result["primary"] = result["contrasts"]["tape"]["joint_minus_control_pp"]
    print(result["contrasts"])
    dest = reference.DIR / "recovery_results"
    stats.save(dest.with_suffix(".csv"), stats.csv_text(sum(rows.values(), [])), write)
    result["csv"] = p.digest(dest.with_suffix(".csv"))
    stats.save(dest.with_suffix(".json"), result, write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    report(q.parse_args().write)
