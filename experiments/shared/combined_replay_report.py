"""Match every historical case to its trace, previous result and camera schedule."""

from __future__ import annotations

import argparse
import csv
import io
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import turn_report
from .combined_repeat import FAMILIAR, HOME, OUT, SOURCE, TOTAL, blocks, config, grid, signature
from .exploration import trial
from .horizon_report import reference
from .transcript import DOCS, FITS, check, emit, inventory, read, sha
from .transfer import receipt
from .transfer_report import describe, pair

LEDGER = HOME / "regression.csv"
RESULT = HOME / "regression.json"
PREFIX = HOME / "prefix.json"
EXTERNAL = HOME / "secondary.json"
HEADER = "source task clock draw fit index row episode start first digest".split()
METHOD = {"five": "unified", "ten": "rolling", "final": "rolling_final"}


@lru_cache
def load(name):
    return list(csv.DictReader((DOCS / (name + ".csv")).read_text().splitlines()))


def cols(rows, prefix="unified", seeds=FITS):
    return np.asarray([[int(r[f"{prefix}_{s}"] or 0) for s in seeds] for r in rows])


def index(r):
    return tuple(int(r[k]) for k in ("row", "episode", "start"))


@lru_cache
def ids(b):
    if b.panel == "horizon":
        tab = [r for r in reference() if r["task"] == b.task]
        expected = [
            (i * (b.offset + 1), int(r["source_episode"]), int(r["start"]))
            for i, r in enumerate(tab)
        ]
    elif b.panel == "turns":
        expected = [(i * (b.offset + 1), i, 0) for i in range(b.n)]
    elif b.panel in FAMILIAR:
        expected = [
            index(r)
            for r in load("transfer/public-familiar")
            if (r["panel"], r["task"], int(r["eval_seed"])) == (b.panel, b.task, b.seed)
        ]
    elif b.panel in SOURCE:
        expected = [index(r) for r in load("confirmation/draws") if r["panel"] == b.panel]
    else:
        expected = [index(r) for r in load(b.panel + "/" + b.interface)]
    check(len(expected) == len(set(expected)) == b.n, "Unique rows within each draw")
    return expected


@lru_cache
def earlier(b):
    """Return the earlier controller at the same start and feedback interval if available."""
    if b.panel == "horizon":
        rows = [r for r in load("turn_return/public") if r["task"] == b.task]
        key = [
            (int(r["case"]) * (b.offset + 1), int(r["source_episode"]), int(r["start"]))
            for r in rows
        ]
        check(key == ids(b), "Public long starts")
        return cols(rows, METHOD[b.clock])
    if b.panel == "turns":
        rows = [r for r in load("turn_return/outcomes") if r["method"] == METHOD[b.clock]]
        check(
            all(
                (int(r["fit"]), int(r["index"])) == (FITS[i // b.n], i % b.n)
                for i, r in enumerate(rows)
            ),
            "Turn starts",
        )
        return np.array([int(r["first"]) for r in rows]).reshape(3, b.n).T
    if b.panel in SOURCE or b.panel in FAMILIAR:
        use = b.panel in SOURCE
        rows = [
            r
            for r in load("transfer/short" if use else "transfer/public-familiar")
            if r["panel"] == b.panel
            and r["task"] == b.task
            and (use or int(r["eval_seed"]) == b.seed)
        ]
        check([index(r) for r in rows] == ids(b), "Short starts")
        return cols(rows)
    if b.panel == "transfer" and b.clock == "ten":
        return None
    path = b.panel if b.clock == "five" else "interval"
    name = "unified" if b.clock == "five" else "selected"
    out = []
    for s in FITS:
        rows = [
            r
            for r in load(path + "/outcomes")
            if r["panel"] == b.interface and r["method"] == name and int(r["seed"]) == s
        ]
        check([index(r) for r in rows] == ids(b), "Long archived starts")
        out.append([int(r["first"]) for r in rows])
    return np.array(out).T


def fields(b, s, j):
    return (b.panel, b.task, b.clock, b.seed, s, j, *ids(b)[j])


def extract(raw):
    files = inventory("unified-regression")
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


def decode(text):
    src = csv.reader(io.StringIO(text))
    check(next(src) == HEADER, "Ledger columns")
    out = {}
    for b, s in grid():
        if b not in out:
            out[b] = np.zeros((b.n, len(FITS)), np.int32)
        for j in range(b.n):
            row = next(src)
            check(row[:-2] == [str(v) for v in fields(b, s, j)], "Pairing or order")
            t = int(row[-2])
            check(0 <= t <= b.budget and len(bytes.fromhex(row[-1])) == 32, "Hit or action hash")
            out[b][j, FITS.index(s)] = t
    check(next(src, None) is None and sum(v.size for v in out.values()) == TOTAL, "Total")
    return out


def summary(text, audit):
    values = decode(text)
    groups = {}
    for b in blocks():
        groups.setdefault((b.panel, b.task, b.clock), []).append(b)
    entries = []
    prefix = []
    for (p, task, k), batch in groups.items():
        x = np.vstack([values[b] for b in batch])
        d = batch[0].budget
        same = earlier(batch[0]) is not None
        result = dict(panel=p, task=task, clock=k, budget=d, combined=describe(x, d))
        if same:
            y = np.vstack([earlier(b) for b in batch])
            check(x.shape == y.shape, "Matching dimensions")
            result.update(previous=describe(y, d), comparison=pair(x, y, d), by25=pair(x, y, 25))
        if k == "final":
            y = values[replace(batch[0], clock="ten")]

            def early(a):
                return np.where(a <= d - 5, a, 0)

            prefix.append(
                dict(panel=p, task=task, different=int((early(x) != early(y)).sum()), pairs=x.size)
            )
            result["extra_look"] = pair(x, y, d)
            if p == "horizon":
                public = [r for r in reference() if r["task"] == task]
                result["reference"] = {
                    z: describe(cols(public, z, (42, 43, 44)), d) for z in ("hjepa", "lewm")
                }
        entries.append(result)
    check(sum(v["pairs"] for v in prefix) == audit["pairs"] == 3522, "Prefix coverage")
    return dict(
        sources=signature(),
        ledger=sha(text.encode()),
        attempts=TOTAL,
        panels=entries,
        prefix_outcomes=prefix,
        prefix_digest=sha(PREFIX.read_bytes()),
    )


def secondary(text):
    values = decode(text)
    (b,) = [b for b in values if b.panel == "turns" and b.clock == "final"]
    peers, indices, _ = turn_report.decode(turn_report.EXTRA.read_text(), True)
    original, full, _ = turn_report.decode(turn_report.BASE.read_text(), False)
    check(np.array_equal(full, np.arange(b.n)) and len(indices) == 256, "External subset")
    data = {"combined": values[b][indices], "late_final": original["late_final"][indices], **peers}
    result = {}
    for k, x in data.items():
        result[k] = {"all": describe(x, 90), "groups": [describe(x[j::4], 90) for j in range(4)]}
    return dict(
        study=sha(text.encode()),
        reference=sha(turn_report.EXTRA.read_bytes()),
        indices=indices.tolist(),
        scores=result,
    )


def run(raw, write, external):
    if external:
        check(raw is None and read(RESULT)["ledger"] == sha(LEDGER.read_bytes()), "Inputs")
        data = secondary(LEDGER.read_text())
        emit(EXTERNAL, data, write)
        print([(k, v["all"]["solved"]) for k, v in data["scores"].items()])
        return
    if raw:
        text, audit = extract(raw)
        emit(PREFIX, audit, write)
    else:
        check(not write, "Need raw traces")
        text, audit = LEDGER.read_text(), read(PREFIX)
    result = summary(text, audit)
    emit(LEDGER, text, write)
    emit(RESULT, result, write)
    print(result["attempts"], len(result["panels"]), audit["pairs"], len(audit["changed"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--external", action="store_true")
    run(**vars(cli.parse_args()))
