"""Reconstruct v2 on earlier draws. None of these outcomes enters model selection."""

from __future__ import annotations

import argparse
import csv
import io
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import combined_replay_report as base
from . import turn_report
from .combined_repeat import TOTAL, blocks, grid
from .combined_replay_report import HEADER, cols, decode, fields, ids, index
from .exploration import trial
from .horizon_report import reference
from .transcript import check, emit, inventory, read, sha
from .transfer import receipt
from .transfer_report import describe, pair
from .v2_fit import HOME
from .v2_repeat import OUT, config, signature

LEDGER = HOME / "regression.csv"
RESULT = HOME / "regression.json"
PREFIX = HOME / "prefix.json"
EXTERNAL = HOME / "secondary.json"


def extract(raw):
    files = inventory("unified-v2-regression")
    seen = set()
    audit = dict(pairs=0, commands=0, changed=[])
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(HEADER)
    for b, s in grid():
        path = raw / b.filename(s)
        proof = path.with_suffix(".verified.json")
        for q in (path, proof):
            name = str(OUT / q.relative_to(raw))
            check(name not in seen and files[name]["sha256"] == sha(q.read_bytes()), "Archive")
            seen.add(name)
        doc = read(path)
        rows = doc["records"]
        check(len(rows) == b.n and doc["config"] == config(b, s), "Trace provenance")
        check(receipt(path, signature(), rows) == read(proof), "Replay")
        if b.clock == "final":
            other = read(raw / replace(b, clock="ten").filename(s))["records"]
        for j, r in enumerate(rows):
            check(index(r) == ids(b)[j], "Identity")
            h = trial(r, 5 if b.task == "cube" else 2, b.budget)
            w.writerow((*fields(b, s, j), h, r["actions_sha256"]))
            if b.clock == "final":
                q = other[j]
                check(index(q) == index(r), "Wrong timing pair")
                d = b.budget - 5
                a, z = [np.asarray(v["actions"][:d]) for v in (r, q)]
                audit["pairs"] += 1
                m = min(len(a), len(z))
                audit["commands"] += m
                if not np.array_equal(a, z):
                    audit["changed"].append(
                        dict(
                            panel=b.panel,
                            task=b.task,
                            fit=s,
                            index=j,
                            first_final=h,
                            first_ten=q["first_hit"],
                            counts=[len(a), len(z)],
                            maximum=float(np.abs(a[:m] - z[:m]).max()),
                        )
                    )
    check(seen == set(files), "Additional archive file")
    check(audit["pairs"] == 3522, "Prefix count")
    return buf.getvalue(), audit


def prior():
    text = base.LEDGER.read_text()
    check(sha(text.encode()) == read(base.RESULT)["ledger"], "Previous comparison")
    return decode(text)


def summary(text, audit):
    values = decode(text)
    previous = prior()
    groups = {}
    for b in blocks():
        groups.setdefault((b.panel, b.task, b.clock), []).append(b)
    entries = []
    prefix = []
    for (p, task, k), batch in groups.items():
        x, y = (np.vstack([v[b] for b in batch]) for v in (values, previous))
        d = batch[0].budget
        stats = dict(
            panel=p,
            task=task,
            clock=k,
            budget=d,
            v2=describe(x, d),
            combined=describe(y, d),
            comparison=pair(x, y, d),
            by25=pair(x, y, 25),
        )
        if k == "final":
            strict = values[replace(batch[0], clock="ten")]
            early = (np.where(a <= d - 5, a, 0) for a in (x, strict))
            a, b = early
            prefix.append(dict(panel=p, task=task, different=int((a != b).sum()), pairs=x.size))
            stats["extra_look"] = pair(x, strict, d)
            if p == "horizon":
                public = [r for r in reference() if r["task"] == task]
                stats["reference"] = {
                    m: describe(cols(public, m, (42, 43, 44)), d) for m in ("hjepa", "lewm")
                }
        entries.append(stats)
    check(sum(r["pairs"] for r in prefix) == audit["pairs"] == 3522, "Pair coverage")
    return dict(
        sources=signature(),
        ledger=sha(text.encode()),
        prior=sha(base.LEDGER.read_bytes()),
        attempts=TOTAL,
        panels=entries,
        prefix_outcomes=prefix,
        prefix_digest=sha(PREFIX.read_bytes()),
    )


def secondary(text):
    values = decode(text)
    old = prior()
    (b,) = [b for b in values if b.panel == "turns" and b.clock == "final"]
    peers, indices, _ = turn_report.decode(turn_report.EXTRA.read_text(), True)
    match, full, _ = turn_report.decode(turn_report.BASE.read_text(), False)
    check(len(indices) == 256 and np.array_equal(full, np.arange(b.n)), "Reference subset")
    data = {
        "v2": values[b][indices],
        "combined": old[b][indices],
        "late_final": match["late_final"][indices],
        **peers,
    }
    result = {
        k: dict(
            all=describe(x, 90),
            groups=[describe(x[j::4], 90) for j in range(4)],
            first25=int(((x > 0) & (x <= 25)).sum()),
            first50=int(((x > 0) & (x <= 50)).sum()),
        )
        for k, x in data.items()
    }
    return dict(
        study=sha(text.encode()),
        previous=sha(base.LEDGER.read_bytes()),
        reference=sha(turn_report.EXTRA.read_bytes()),
        indices=indices.tolist(),
        scores=result,
    )


def run(raw, write, external):
    if external:
        check(raw is None and read(RESULT)["ledger"] == sha(LEDGER.read_bytes()), "Ledger")
        report = secondary(LEDGER.read_text())
        emit(EXTERNAL, report, write)
        print({k: v["all"]["solved"] for k, v in report["scores"].items()})
        return
    if raw:
        text, audit = extract(raw)
    else:
        check(not write, "Writing requires original records")
        text, audit = LEDGER.read_text(), read(PREFIX)
    emit(LEDGER, text, write)
    emit(PREFIX, audit, write)
    doc = summary(text, audit)
    emit(RESULT, doc, write)
    print(doc["attempts"], len(doc["panels"]), len(audit["changed"]), doc["ledger"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--external", action="store_true")
    run(**vars(parser.parse_args()))
