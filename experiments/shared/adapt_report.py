"""Rebuild calibration practice results from replayed requests and effective actions."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .adapt_practice import (
    FITS,
    HOME,
    MODES,
    OUT,
    STEPS,
    TOTAL,
    TRIALS,
    apply,
    effective,
    name,
    policy_spec,
)
from .adapt_practice import describe as config
from .placement_report import rank
from .transcript import check, emit, inventory, read, sha
from .transfer import pool, receipt
from .transfer_lock import lock
from .transfer_report import describe, hits, pair
from .turn_return import GOAL, Arcs, read_cases
from .turn_test import commands

TABLE = HOME / "practice.csv"
REPORT = HOME / "practice.json"
PROOF = HOME / "drift.json"
COLUMNS = "mode step method fit index group hit".split()


def inverse(case, i):
    result = []
    for t, (x, y) in enumerate(case["path"]):
        a = apply([1.0, 0.0], "drift", i, t)[1]
        b = apply([0.0, 1.0], "drift", i, t)[0]
        det = 1.0 - a * b
        result.append(((x - y * b) / det, (y - x * a) / det))
    return np.asarray(result, dtype="<f4")


def evidence(cases, sig, first):
    check(len(first) == len(cases) == 256 and all(0 <= t <= GOAL for t in first), "Cases")
    requests = np.stack([inverse(c, i) for i, c in enumerate(cases)])
    actual = np.stack(
        [effective(dict(actions=u, episode=i), "drift") for i, u in enumerate(requests)]
    )
    target = np.array([c["path"] for c in cases])
    return dict(
        source=sig,
        first=first,
        maximum=float(abs(requests).max()),
        solved=sum(t > 0 for t in first),
        commands=sha(requests.tobytes()),
        physical=sha(actual.tobytes()),
        peak_change=float(abs(target - actual).max()),
    )


def witness(write):
    db = Arcs("practice")
    first = []
    with pool(db.panel, 1) as envs:
        env = envs[0]
        for i, c in enumerate(db.source):
            u = inverse(c, i)
            check(np.max(abs(u)) <= 1, "Inverse bounds")
            db.configure(env, int(db.rows[i]), GOAL, 0)
            hit = 0
            for j, a in enumerate(effective(dict(episode=i, actions=u), "drift"), 1):
                _, _, done, stop, _ = env.step(a)
                check(not stop, "Truncated")
                if done and not hit:
                    hit = j
            first.append(hit)
    data = evidence(db.source, db.digest, first)
    print("Feasible", data["solved"], "peak", data["maximum"])
    emit(PROOF, data, write)


def grid():
    for t in STEPS:
        for mode in MODES:
            for k in TRIALS:
                for col, s in enumerate(FITS):
                    yield t, mode, k, col, s


def extract(raw):
    files = inventory("unified-adaptation")
    used = set()
    prior, _ = lock()
    scenes, sig = read_cases("practice")
    data = io.StringIO()
    w = csv.writer(data, lineterminator="\n")
    w.writerow(COLUMNS)
    for t, mode, k, _, s in grid():
        f = name(mode, t, s, k)
        ledger = raw / f
        proof = ledger.with_suffix(".verified.json")
        for path in (ledger, proof):
            label = str(OUT / path.relative_to(raw))
            check(label not in used and sha(path.read_bytes()) == files[label]["sha256"], "File")
            used.add(label)
        obj = read(ledger)
        expected = config(s, k, t, mode, SimpleNamespace(digest=sig), policy_spec(prior, k, s, t))
        check(expected == obj["config"], "Model")
        check(read(proof) == receipt(ledger, "development", obj["records"]), "Physics")
        for i, (c, r) in enumerate(zip(scenes, obj["records"], strict=True)):
            commands(r, i, "unified")
            check(sha(effective(r, mode).tobytes()) == r["effective_sha256"], "Applied actions")
            w.writerow([mode, t, k, s, i, c["kind"], r["first_hit"]])
    check(used == set(files) and len(used) == 288, "Grid")
    return data.getvalue()


def decode(text):
    scenes, sig = read_cases("practice")
    proof = read(PROOF)
    check(
        proof == evidence(scenes, sig, proof["first"]) and proof["maximum"] <= 1, "Drift controls"
    )
    rows = csv.reader(io.StringIO(text))
    check(next(rows) == COLUMNS, "Fields")
    table = {(t, m): {k: np.empty((256, 3), int) for k in TRIALS} for t in STEPS for m in MODES}
    n = 0
    for t, mode, k, j, s in grid():
        for i, case in enumerate(scenes):
            *prefix, first = next(rows)
            check(
                prefix == [mode, str(t), k, str(s), str(i), case["kind"]] and 0 <= int(first) <= 90,
                "Case",
            )
            table[t, mode][k][i, j] = int(first)
            n += 1
    check(n == TOTAL and next(rows, None) is None, "Trials")
    return table


def report(text):
    results = {}
    tables = decode(text)
    for k in TRIALS:
        points = cost = 0
        panels = {}
        for (t, mode), arms in tables.items():
            a, b = arms[k], arms["ordinary"]
            w = 3 if mode == "nominal" else 1
            points += w * sum(
                weight * int(hits(a, tau).sum()) for tau, weight in [(25, 2), (50, 1), (90, 4)]
            )
            cost += w * int(np.where(a, a, 90).sum())
            panels[f"{mode}_{t}"] = dict(
                **describe(a, 90), changes={str(tau): pair(a, b, tau) for tau in (25, 50, 90)}
            )
        results[k] = dict(points=points, cost=cost, panels=panels)
    return dict(ledger=sha(text.encode()), total=TOTAL, methods=results, selected=rank(results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--witness", action="store_true")
    args = p.parse_args()
    if args.witness:
        witness(args.write)
    else:
        check(args.raw or not args.write, "Require traces")
        text = extract(args.raw) if args.raw else TABLE.read_text()
        result = report(text)
        emit(TABLE, text, args.write)
        emit(REPORT, result, args.write)
        print(
            result["total"],
            result["selected"],
            {k: v["points"] for k, v in result["methods"].items()},
        )
