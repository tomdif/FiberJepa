"""Grade the complete registered long transfer. A missing rollout blocks analysis."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .exploration import trial
from .transcript import FITS, check, emit, inventory, read, sha
from .transfer import ARMS, OUT, PUSH, ROOM, STEPS, N, filename, receipt
from .transfer_draw import BASE
from .transfer_lock import COMPARISONS, LEVEL, RANDOM, SAMPLES, TOTAL, draws, grid, lock

TABLE = BASE / "outcomes.csv"
SUMMARY = BASE / "summary.json"
PROOF = BASE / "prefix.json"
ID = ("index", "row", "episode", "start", "family", "practice", "reserve")
HEAD = ("panel", *ID, "method", "seed", "first")
SENSITIVITY = (625, 760, 980)


def extract(raw):
    frozen, key = lock()
    manifest = inventory("shared-transfer")
    stream = io.StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(HEAD)
    commands = {}
    proof = {}
    supplied = set()
    for panel, seed, method in grid():
        ref = draws(panel)
        path = filename(panel, seed, method)
        data = raw / path
        audit = data.with_suffix(".verified.json")
        for p in (data, audit):
            address = str(OUT / p.relative_to(raw))
            check(sha(p.read_bytes()) == manifest[address]["sha256"], "Raw file digest")
            supplied.add(address)
        doc = read(data)
        cfg = {
            **frozen["panels"][panel],
            "policy": frozen["policies"][str(seed)][method],
            "lock": key,
            "variant": method,
        }
        check(doc["config"] == cfg, "Configuration mismatch")
        records = doc["records"]
        check(read(audit) == receipt(data, key, records), "Missing replay proof")
        prefix = []
        for r, d in zip(records, ref, strict=True):
            h = trial(r, 2, STEPS[panel])
            check(all(r[k] == d[k] for k in ("row", "episode", "start")), "Draw alignment")
            w.writerow([panel, *(d[k] for k in ID), method, seed, h])
            if panel == PUSH and method in ("unified", "short"):
                prefix.append(np.asarray(r["actions"][:50], dtype="<f4"))
        if prefix:
            commands[seed, method] = prefix
    check(set(manifest) == supplied, "Trace inventory")
    for seed in FITS:
        a, b = commands[seed, "unified"], commands[seed, "short"]
        mismatches = []
        for j, (x, y) in enumerate(zip(a, b, strict=True)):
            n = min(len(x), len(y))
            if x.shape != y.shape or x.tobytes() != y.tobytes():
                mismatches.append(
                    dict(
                        index=j,
                        steps=[len(x), len(y)],
                        max_abs=float(np.max(np.abs(x[:n] - y[:n]))),
                    )
                )
        proof[str(seed)] = dict(
            checked=len(a),
            differences=mismatches,
            prefix_hashes=[sha(b"".join(u.tobytes() for u in v)) for v in (a, b)],
        )
    return stream.getvalue(), proof


def decode(text):
    data = csv.DictReader(io.StringIO(text))
    check(tuple(data.fieldnames) == HEAD, "Unexpected header")
    result = {p: {a: np.empty((N[p], len(FITS)), dtype=int) for a in ARMS[p]} for p in N}
    num = 0
    for p, s, a in grid():
        for row in draws(p):
            x = next(data)
            check((p, s, a) == (x["panel"], int(x["seed"]), x["method"]), "Method order")
            check(all(int(x[k]) == row[k] for k in ID), "Source order")
            hit = int(x["first"])
            check(0 <= hit <= STEPS[p], "First hit")
            result[p][a][row["index"], FITS.index(s)] = hit
            num += 1
    check(num == TOTAL and next(data, None) is None, "Incomplete ledger or excess data")
    return result


def hits(first, deadline):
    return (first > 0) & (first <= deadline)


def pair(a, b, limit):
    check(a.shape == b.shape and a.ndim == 2 and a.size > 0, "Unpaired")
    x, y = hits(a, limit), hits(b, limit)
    gains = int(np.sum(x & ~y))
    losses = int(np.sum(~x & y))
    diff = x.sum(1) - y.sum(1)
    return dict(
        wins=gains,
        losses=losses,
        pp=round(100 * (gains - losses) / a.size, 7),
        cases_better=int((diff > 0).sum()),
        cases_worse=int((diff < 0).sum()),
        by_fit=(x.sum(0) - y.sum(0)).tolist(),
    )


def describe(a, budget):
    ok = a > 0
    effort = np.where(ok, a, budget)
    hist = np.bincount(a.ravel(), minlength=budget + 1)[1:]
    return dict(
        attempts=a.size,
        cases=len(a),
        solved=int(ok.sum()),
        per_fit=ok.sum(0).tolist(),
        fits_solved=np.bincount(ok.sum(1), minlength=4).tolist(),
        capped_mean=round(float(effort.mean()), 7),
        by_command=hist.cumsum().tolist(),
    )


def clustered(changes, family, rng, n=SAMPLES):
    """Every sampled family contributes all its cases and their three fitted results."""
    check(changes.ndim == 2 and len(family) == len(changes) and n > 0, "Group assignment")
    _, idx, num = np.unique(family, return_inverse=True, return_counts=True)
    g = len(num)
    by_group = np.zeros((g, changes.shape[1] + 1), np.int64)
    by_group[:, 0] = num * len(FITS)
    np.add.at(by_group[:, 1:], idx.reshape(-1), changes)
    buffer = np.empty((n, changes.shape[1]))
    for i in range(0, n, 512):
        select = rng.integers(g, size=(min(n - i, 512), g))
        v = by_group[select].sum(axis=1)
        buffer[i : i + len(v)] = 100 * v[:, 1:] / v[:, :1]
    return buffer


def contrasts(scores, ids, n=SAMPLES):
    rng = np.random.default_rng(RANDOM)
    out = []
    for panel in (PUSH, ROOM):
        values = scores[panel]
        family = [r["family"] for r in ids[panel]]
        tests = [(a, b) for p, a, b in COMPARISONS if p == panel]
        changes = np.column_stack(
            [(values[a] > 0).sum(1) - (values[b] > 0).sum(1) for a, b in tests]
        )
        res = clustered(changes, family, rng, n)
        for j, (a, b) in enumerate(tests):
            x, y = values[a], values[b]
            tail = (1 - LEVEL) * 0.5
            ci = np.quantile(res[:, j], [tail, 1 - tail], method="linear")
            out.append(
                dict(
                    panel=panel,
                    method=a,
                    control=b,
                    final=pair(x, y, STEPS[panel]),
                    early={str(t): pair(x, y, t) for t in (25, 50, 75)},
                    adjusted_pp=ci.round(7).tolist(),
                    interval95_pp=np.quantile(res[:, j], [0.025, 0.975]).round(7).tolist(),
                    supported=bool(ci[0] > 0),
                )
            )
    check([(r["panel"], r["method"], r["control"]) for r in out] == list(COMPARISONS), "Test order")
    return out


def stats(text, proof):
    frozen, key = lock()
    tables = decode(text)
    ids = {p: draws(p) for p in N}
    data = {}
    for p in N:
        data[p] = dict(
            cases=len(ids[p]),
            groups=len({r["family"] for r in ids[p]}),
            budget=STEPS[p],
            table={m: describe(a, STEPS[p]) for m, a in tables[p].items()},
        )
    for s in FITS:
        v = proof[str(s)]
        check(v["checked"] == N[PUSH], "Partial prefix")
        check(bool(v["differences"]) == (len(set(v["prefix_hashes"])) == 2), "Prefix digest")
    extra = {}
    for label, keep in (
        ("new_layouts", np.array([r["practice"] == 0 for r in ids[PUSH]])),
        ("unique_starts", ~np.isin(np.arange(N[PUSH]), SENSITIVITY)),
    ):
        x = {k: v[keep] for k, v in tables[PUSH].items()}
        extra[label] = dict(
            cases=int(keep.sum()),
            groups=len({r["family"] for i, r in enumerate(ids[PUSH]) if keep[i]}),
            table={k: describe(a, STEPS[PUSH]) for k, a in x.items()},
            pairs=[
                dict(method=a, control=b, **pair(x[a], x[b], STEPS[PUSH]))
                for p, a, b in COMPARISONS
                if p == PUSH
            ],
        )
    check(
        extra["new_layouts"]["cases"] == 213 and extra["new_layouts"]["groups"] == 23,
        "Reset definition",
    )
    return dict(
        registration=key,
        ledger=sha(text.encode()),
        trials=TOTAL,
        primary=contrasts(tables, ids),
        bootstrap=frozen["bootstrap"],
        prefix_differences=sum(len(v["differences"]) for v in proof.values()),
        panels=data,
        sensitivity=extra,
    )


def main(raw=None, write=False):
    check(not write or raw, "Raw traces required")
    text, proof = extract(raw) if raw else (TABLE.read_text(), read(PROOF))
    summary = stats(text, proof)
    emit(TABLE, text, write)
    emit(PROOF, proof, write)
    emit(SUMMARY, summary, write)
    for p, row in summary["panels"].items():
        print(p, {m: r["solved"] for m, r in row["table"].items()})
    for v in summary["primary"]:
        print(v["panel"], v["method"], v["control"], v["final"]["pp"], v["adjusted_pp"])
    print("Verified", summary["trials"], "attempts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    main(**vars(p.parse_args()))
