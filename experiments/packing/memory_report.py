"""Verify sparse observations, whole-arm history and matched start pairs."""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np

from . import analysis as stats
from . import memory_study as study
from . import protocol as p
from . import reference, trial, visual
from . import seam_study as src
from . import visual_report as audit
from . import visual_study as raw

COMPARE = (
    ("full4", "checked4"),
    ("full1", "still1"),
    ("full1", "checked1"),
    ("full4", "intent4"),
    ("full4", "still4"),
    ("checked4", "still4"),
    ("intent4", "checked4"),
    ("full4", "full1"),
)


def evaluate(n, m, g, t, i, x, start):
    row, v = audit.record(n, m, g, t, i, x, start, targets=x["sites"])
    period, rule = study.WAYS[m]
    k = np.arange(1, len(x["scan"]))
    j = x["selected"][:-1]
    y = x["actual"][k, j] * 0.1 + visual.ORIGIN
    old = x["estimates"][k - 1, j, :4]
    observed = x["estimates"][k, j, 4] != 0
    empty = k % period != 0
    p.check(not (observed & empty).any(), "Evidence during a blackout")
    request = x["intent"][:-1]
    failed = np.diff(x["miss_count"]) > 0
    proposed = x["prior"][1:]
    if rule != "full":
        expected = {
            "still": old,
            "intent": request,
            "checked": np.where(failed[:, None], old, request),
        }
        np.testing.assert_array_equal(proposed, expected[rule])
    updated = x["estimates"][k, j, :4]
    np.testing.assert_array_equal(updated[~observed], proposed[~observed])
    err = 1000 * np.linalg.norm(proposed[:, :3] - y, axis=1)
    row.update(
        images=1 + int((~empty).sum()),
        updates=int((~observed).sum()),
        missing_frame=int(empty.sum()),
        missing_object=int((~empty & ~observed).sum()),
        priors=len(err),
        prior_errors=int((err > 10).sum()),
        prior_sum_mm=audit.rounded(err.sum()),
        prior_over_40=int((err > 40).sum()),
        failed_intervals=int(failed.sum()),
    )
    v.update(
        prior=err,
        missing=err[~observed],
        withheld=err[empty],
        destination=1000 * np.linalg.norm(request[:, :3] - y, axis=1),
        prior_failed=err[failed],
        prior_clean=err[~failed],
        after=1000 * np.linalg.norm(updated[:, :3] - y, axis=1),
    )
    return row, v


def scores(rows, traces):
    # Some combinations have no fallback or failed grasps. Keep those cells empty.
    cols = ("goal", "scene", "chosen", "terminal")
    d = audit.scores(rows, [{k: v[k] for k in cols} for v in traces])
    for key in traces[0]:
        if key not in cols:
            values = np.concatenate([v[key] for v in traces])
            d["mm"][key] = audit.metrics(values) if len(values) else None
    for key in (
        "images",
        "updates",
        "missing_frame",
        "missing_object",
        "priors",
        "prior_errors",
        "prior_over_40",
        "failed_intervals",
    ):
        d[key] = sum(r[key] for r in rows)
    return d


def report(n, write=False):
    lock = study.verify()
    table = {m: [] for m in study.WAYS}
    errors = {m: [] for m in table}
    info = dict(
        protocol=lock,
        draws=stats.DRAWS,
        seed=stats.SEED,
        models={},
        comparisons={},
        replays={m: [] for m in table},
        reconstructed={m: [] for m in table},
    )
    with study.settings(n):
        for t in range(1, 6):
            for g in p.GROUPS:
                first = {}
                for m in table:
                    d = src.read(m, g, t)
                    _, h, a, r = src.paths(m, g, t)
                    p.check(
                        json.loads(a.read_text()) == src.replay_stamp(d, h),
                        "Physics or observations",
                    )
                    info["replays"][m].append(p.digest(a))
                    if g == p.GROUPS[0]:
                        p.check(json.loads(r.read_text()) == src.proof(d, h), "Planner")
                        info["reconstructed"][m].append(p.digest(r))
                    for i, (x, start) in enumerate(
                        zip(raw.unpack(d), trial.identities(d), strict=True)
                    ):
                        pair = p.key(
                            x["initial"],
                            x["goal"],
                            x["issued_goal"],
                            x["target_rgb"],
                            x["sites"],
                            x["rgb"][0],
                            x["estimates"][0],
                            x["chunks"][0],
                            x["intent"][0],
                        )
                        p.check(pair == first.setdefault(i, pair), "Different initial conditions")
                        row, v = evaluate(n, m, g, t, i, x, start)
                        table[m].append(row)
                        errors[m].append(v)
    old = set()
    for source in (f"cameras{n}.csv", f"seams{n}_results.csv"):
        with (reference.DIR / source).open() as f:
            old.update(r["start"] for r in csv.DictReader(f))
    for m, rows in table.items():
        starts = {r["start"] for r in rows}
        p.check(
            len(starts) == len(rows) == 400
            and not starts.intersection(old)
            and len(set(info["replays"][m])) == 40
            and len(set(info["reconstructed"][m])) == 5,
            "Coverage",
        )
        e = errors[m]
        d = scores(rows, e)
        info["models"][m] = dict(
            all=d, by_task=[scores(rows[i : i + 80], e[i : i + 80]) for i in range(0, 400, 80)]
        )
        print(
            n,
            m,
            *(d[k] for k in ("solved", "commands", "misses", "images", "updates")),
            d["mm"]["prior"]["mean"],
            flush=True,
        )
    for a, b in COMPARE:
        d = audit.compare(table[a], table[b])
        d["only_first"] = d.pop("only_pictures")
        d["only_second"] = d.pop("only_control")
        info["comparisons"][a + "_minus_" + b] = d
    info["primary"] = info["comparisons"]["full4_minus_checked4"]["saved"]
    out = reference.DIR / f"memory{n}_results"
    stats.save(out.with_suffix(".csv"), stats.csv_text(sum(table.values(), [])), write)
    info["trials"] = p.digest(out.with_suffix(".csv"))
    stats.save(out.with_suffix(".json"), info, write)
    print(info["primary"])


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("size", type=int, choices=study.SALTS)
    q.add_argument("--write", action="store_true")
    args = q.parse_args()
    report(args.size, args.write)
