"""Check all event tapes and separate missed goals, hand clearance and placement precision."""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import analysis as stats
from . import dense, layouts, trial, withdraw
from . import protocol as p


def check_replay(d, meta, paths, model):
    _, receipt, audit = paths
    p.check(meta["weight"] == stats.weight(model), "Different motion model")
    r = dict(
        actions=p.key(d["actions"]),
        metrics=p.key(d["metrics"]),
        length=int(d["length"].sum()),
        end=p.key(d["end"]),
        receipt=p.digest(receipt),
    )
    p.check(json.loads(audit.read_text()) == r, "Missing or incorrect replay")
    return p.digest(audit)


def details(d, meta, name, family, n, block):
    cuts = trial.split_arrays(d, "metrics", "length")
    entries = []
    for i, trace in enumerate(cuts):
        h = trace[-layouts.HOLD :].astype(np.float64)
        waiting = int(d["wait"][i])
        ready = waiting == layouts.QUIET
        state = h[:, 0].max()
        low = h[:, 1].min()
        closure = h[:, 2].max()
        settled = bool(d["settled"][i])
        precise = bool(d["precise"][i])
        if not ready:
            reason = "no_quiet_window"
        elif low <= 0.12:
            reason = "height"
        elif closure >= 0.2:
            reason = "aperture"
        elif not settled:
            reason = "placement"
        else:
            reason = "pass"
        # Stored metrics are float32, but the simulator grades in float64.
        if abs(low - 0.12) > 1e-7 and abs(closure - 0.2) > 1e-7 and abs(state - 0.04) > 1e-7:
            p.check((reason == "pass") == settled, "Inconsistent clearance")
        drop = 0.0
        if ready:
            drop = (trace[-waiting - 1, 1] - low) * 1000
        entries.append(
            dict(
                method=name,
                cubes=n,
                family=family,
                index=block * dense.BATCH + i,
                seed=int(d["seed"][i]),
                start=meta["starts"][i],
                commands=int(d["length"][i]),
                misses=int(d["misses"][i]),
                first_step=int(d["first"][i]),
                first=int(d["first"][i] > 0),
                declared=int(waiting > 0),
                quiet=int(ready),
                wait=waiting,
                clear=int(d["clear"][i]),
                settled=int(settled),
                precise=int(precise),
                geometry40=int(ready and state <= 0.04),
                geometry10=int(ready and state <= 0.01),
                reason=reason,
                max_mm=round(float(state * 1000), 6),
                min_height_mm=round(float(low * 1000), 6),
                closure=round(float(closure), 7),
                drop_mm=round(float(drop), 6) if ready else None,
            )
        )
    return entries


def arr(rows, k):
    return np.asarray([r[k] for r in rows])


def summary(rows):
    complete = [r for r in rows if r["quiet"]]
    out = {
        k: int(arr(rows, k).sum())
        for k in (
            "first",
            "declared",
            "quiet",
            "clear",
            "geometry40",
            "geometry10",
            "settled",
            "precise",
            "commands",
            "misses",
        )
    }
    out.update(
        n=len(rows),
        mean_commands=float(arr(rows, "commands").mean()),
        causes={
            s: sum(r["reason"] == s for r in rows)
            for s in ("no_quiet_window", "height", "aperture", "placement", "pass")
        },
    )
    out["median_when_quiet"] = {
        k: float(np.median(arr(complete, k))) if complete else None
        for k in ("max_mm", "min_height_mm", "drop_mm")
    }
    if out["settled"] == len(rows):
        out["one_sided_lower"] = stats.ceiling(len(rows))
    return out


def compare(a, b):
    """A minus B. Family-major order is required for the stratified draws."""
    for k in ("family", "index", "seed", "start"):
        np.testing.assert_array_equal(arr(a, k), arr(b, k))
    out = {}
    for k in ("first", "settled", "precise", "geometry40", "commands", "misses"):
        delta = arr(a, k) - arr(b, k)
        scale = 1 if k in ("commands", "misses") else 100
        out[k] = dict(
            **stats.uncertainty(delta * scale, 100),
            higher=int((delta > 0).sum()),
            lower=int((delta < 0).sum()),
        )
    return out


def report(n, write=False, *, second=False):
    if second:
        p.check(n == 32, "Only the 32-cube intervention was registered")
    lock = withdraw.verify() if second else dense.verify()
    methods = withdraw.ARMS if second else dense.METHODS
    arms = {m: [] for m in methods}
    replay = {m: [] for m in methods}
    for family in layouts.FAMILIES:
        for block in range(10):
            pair = []
            for m in methods:
                if second:
                    k = (family, block, m)
                    data, meta = withdraw.rows(k)
                    files = withdraw.paths(*k)
                else:
                    k = (n, family, block, m, "reserve")
                    data, meta = dense.read(k)
                    files = dense.paths(*k)
                arm = "fiber" if second else m
                replay[m].append(check_replay(data, meta, files, arm))
                arms[m].extend(details(data, meta, m, family, n, block))
                pair.append(data)
            if second:
                withdraw.paired(*pair)
            for key in ("initial", "scoring", "seed", "goal"):
                np.testing.assert_array_equal(pair[0][key], pair[1][key])
    left, right = methods[::-1] if second else methods
    info = dict(
        lock=lock,
        cubes=n,
        cap=layouts.LIMIT[n],
        draws=stats.DRAWS,
        seed=stats.SEED,
        methods={},
        comparison=left + " minus " + right,
        delta=compare(arms[left], arms[right]),
    )
    for m, rows in arms.items():
        p.check(
            len(set(arr(rows, "start"))) == len(rows) == 400 and len(set(replay[m])) == 40,
            "Repeated example",
        )
        s = summary(rows)
        info["methods"][m] = dict(
            total=s,
            by_family={f: summary([r for r in rows if r["family"] == f]) for f in layouts.FAMILIES},
            settled_pct=stats.uncertainty(arr(rows, "settled") * 100, 100),
            replay=replay[m],
        )
        print(n, m, s, flush=True)
    base = stats.reference.DIR / ("withdraw_results" if second else f"dense{n}")
    stats.save(base.with_suffix(".json"), info, write)
    stats.save(
        base.with_suffix(".csv"), stats.csv_text([r for m in methods for r in arms[m]]), write
    )
    return info


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("sizes", type=int, nargs="+", choices=layouts.SIZES)
    args.add_argument("--write", action="store_true")
    args.add_argument("--withdraw", action="store_true")
    cfg = args.parse_args()
    for size in cfg.sizes:
        report(size, cfg.write, second=cfg.withdraw)
