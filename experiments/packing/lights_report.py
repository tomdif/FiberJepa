"""Recalculate official Lights Out results, fitted operator checks and paired contrasts."""

from __future__ import annotations

import argparse
import json

import numpy as np

from fiberjepa import reflections

from . import analysis as stats
from . import lights, reference
from . import lights_fit as fit
from . import lights_study as study
from . import protocol as p

REF = reference.DIR / "lights_reference.json"
FILE = "puzzle_4x6_5m_8seed.json"
SHA = "e9d701d274a11c0ea4678b82dbe5d2fdbc4211bed3d06b27fd158992ce0315eb"


def source(write=False, fetch=False):
    if fetch:
        path = p.SOURCE / "results" / FILE
        p.check(p.digest(path) == SHA, "Changed W0 results")
        raw = json.loads(path.read_text())["benchmark"]
        p.check(raw["horizon_steps"] == lights.CAP and raw["n_entities"] == fit.SIZE, "Wrong scope")
        rows = []
        for g, r in zip(p.GROUPS, raw["per_seed"], strict=True):
            v = [r["per_task"][f"T{t}"] / 10 for t in range(1, 6)]
            p.check(
                all(x == int(x) for x in v)
                and r["seed"] == g
                and r["n_eps"] == 50
                and sum(v) == r["n_solved"],
                "Incorrect reference",
            )
            rows.append(list(map(int, v)))
        stats.save(REF, dict(sha256=SHA, file=FILE, revision=p.REV, per_group=rows), write)
    r = json.loads(REF.read_text())
    p.check(
        r["file"] == FILE and r["sha256"] == SHA and r["revision"] == p.REV, "Incorrect provenance"
    )
    totals = reference.totals(r["per_group"])
    p.check(
        totals["solved"] == 370 and round(100 * totals["sd"], 2) == 3.16, "Incorrect reported total"
    )
    return {k: totals[k] for k in ("per_task", "solved", "rate", "sd")}


def read(m):
    rows = []
    stamps = []
    digests = []
    for t in range(1, 6):
        for g in p.GROUPS:
            key = m, g, t
            d, h = study.read(key)
            p.check(
                h["motion"] == stats.weight("fiber" if m == "bits" else m),
                "Different motion response",
            )
            _, receipt, audit = study.paths(*key)
            p.check(json.loads(audit.read_text()) == study.replay_key(d, receipt), "Missing replay")
            stamps.append(p.digest(audit))
            digests.append(p.key(d["actions"]))
            a = fit.switches(d["initial"])[0]
            for i in range(10):
                rows.append(
                    dict(
                        method=m,
                        task=t,
                        group=g,
                        index=i,
                        reset=int(d["seed"][i]),
                        start=h["starts"][i],
                        board=p.key(a[i], d["goal"][i]),
                        solved=int(d["solved"][i]),
                        commands=int(d["length"][i]),
                        events=int(d["count"][i]),
                        decisions=int(d["decisions"][i]),
                        misses=int(d["misses"][i]),
                        unexpected=int(d["unexpected"][i]),
                    )
                )
    p.check(
        len(set(r["start"] for r in rows)) == len(rows) == 400 and len(set(stamps)) == 40,
        "Missing resets",
    )
    return rows, stamps, digests


def block(rows):
    return dict(
        n=len(rows),
        boards=len({r["board"] for r in rows}),
        mean_commands=float(np.mean([r["commands"] for r in rows])),
        max_commands=max(r["commands"] for r in rows),
        **{
            k: sum(r[k] for r in rows)
            for k in ("commands", "events", "decisions", "solved", "misses", "unexpected")
        },
    )


def report(write=False, fetch=False):
    model, training = fit.verify()
    tests = reflections.diagnostics(model["operators"])
    p.check(max(tests.values()) < 1.0e-9, "Operators do not commute or invert")
    signed = 1.0 - 2.0 * model["bit_change"].astype(float)
    expected = np.einsum("ij,ki,im->kjm", model["basis"], signed, model["basis"])
    np.testing.assert_allclose(model["operators"], expected, rtol=0, atol=1.0e-10)
    all_rows = []
    raw = {}
    tapes = {}
    info = dict(
        design=study.verify(),
        revision=p.REV,
        reference=source(write, fetch),
        model=p.digest(fit.FIT),
        training=training,
        draws=stats.DRAWS,
        seed=stats.SEED,
        methods={},
        contrasts={},
    )
    for m in lights.ARMS:
        rows, stamps, tapes[m] = read(m)
        raw[m] = rows
        all_rows.extend(rows)
        info["methods"][m] = dict(
            all=block(rows),
            tasks=[block(rows[t * 80 : (t + 1) * 80]) for t in range(5)],
            groups=[block([r for r in rows if r["group"] == g]) for g in p.GROUPS],
            receipts=stamps,
        )
        if m != "fiber":
            for a, b in zip(rows, raw["fiber"], strict=True):
                p.check(a["start"] == b["start"] and a["board"] == b["board"], "Unpaired")
            info["contrasts"][m] = stats.contrast(raw["fiber"], rows)
            info["contrasts"][m]["identical_action_batches"] = sum(
                x == y for x, y in zip(tapes[m], tapes["fiber"], strict=True)
            )
        print(m, block(rows))
    stats.save(reference.DIR / "lights_results.json", info, write)
    stats.save(reference.DIR / "lights.csv", stats.csv_text(all_rows), write)
    return info


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--write", action="store_true")
    a.add_argument("--source", action="store_true")
    args = a.parse_args()
    report(args.write, args.source)
