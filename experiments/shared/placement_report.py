"""Grade the complete intermediate-motion practice screen without inspecting test behavior."""

from __future__ import annotations

import argparse
import csv
import io
from dataclasses import asdict
from pathlib import Path

import numpy as np

from fiber.placement import TRIALS

from .exploration import trial
from .placement import OUT, PANELS
from .transcript import FITS, check, emit, inventory, read, sha
from .transfer import PUSH
from .transfer_draw import BASE
from .transfer_lock import draws, lock
from .transfer_report import describe, hits, pair
from .turn_return import FOLDER, GROUPS, read_cases

LEDGER = FOLDER / "placement.csv"
SUMMARY = FOLDER / "placement.json"
TOTAL = 18432
HEAD = ("source", "method", "fit", "index", "row", "episode", "start", "group", "first")


def sources():
    arcs, sig = read_cases("practice")
    p = BASE / "practice-distance.csv"
    return {
        "archived": ([dict(r, kind="archive") for r in draws(PUSH, True)], sha(p.read_bytes())),
        "composed": (
            [
                dict(kind=r["kind"], row=76 * i, index=i, episode=i, start=0)
                for i, r in enumerate(arcs)
            ],
            sig,
        ),
    }


def prefix(p, k, s, c):
    return (p, k, s, c["index"], c["row"], c["episode"], c["start"], c["kind"])


def extract(raw, *, settings=TRIALS, bundle="unified-placement", base=OUT, expected=None):
    reg, _ = lock()
    manifest = inventory(bundle)
    seen = set()
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(HEAD)
    data = sources()
    for p in PANELS:
        tasks, digest = data[p]
        for k, setting in settings.items():
            for s in FITS:
                rel = Path(p) / str(s) / (k + ".json")
                address = str(base / rel)
                seen.add(address)
                check(sha((raw / rel).read_bytes()) == manifest[address]["sha256"], "Release")
                doc = read(raw / rel)
                if expected is not None:
                    cfg = expected(reg, p, digest, s, k, setting)
                else:
                    cfg = reg["panels"][PUSH].copy()
                    who = reg["policies"][str(s)]["unified"].copy()
                    if k != "original":
                        who.update(placement=asdict(setting))
                    cfg.update(panel=p, source=digest, policy=who, lock="development", variant=k)
                check(doc["config"] == cfg, "Policy or source")
                for r, c in zip(doc["records"], tasks, strict=True):
                    check(all(r[t] == c[t] for t in ("row", "episode", "start")), "Task")
                    w.writerow([*prefix(p, k, s, c), trial(r, 2, 90)])
    check(seen == set(manifest) and len(seen) == 96, "Complete release")
    return text.getvalue()


def decode(text, settings=TRIALS):
    source = csv.reader(io.StringIO(text))
    check(tuple(next(source)) == HEAD, "Header")
    data = sources()
    out = {}
    n = 0
    for p in PANELS:
        tasks, _ = data[p]
        out[p] = {}
        for k in settings:
            a = np.empty((len(tasks), 3), int)
            for j, s in enumerate(FITS):
                for i, c in enumerate(tasks):
                    r = next(source)
                    check(r[:-1] == list(map(str, prefix(p, k, s, c))), "Pairing")
                    a[i, j] = int(r[-1])
                    n += 1
            check(np.all((a >= 0) & (a <= 90)), "Limits")
            out[p][k] = a
    check(next(source, None) is None and n == TOTAL, "Grid")
    return out


def score(a):
    return int(hits(a, 75).sum() + 2 * hits(a, 90).sum()), int(np.where(a > 0, a, 90).sum())


def rank(out):
    return min(out, key=lambda k: (-out[k]["points"], out[k]["cost"], k))


def compare(text, settings=TRIALS, baseline="original"):
    data = decode(text, settings)
    result = {}
    for k in settings:
        trial_score = cost = 0
        item = {}
        for p, table in data.items():
            a = table[k]
            w = 2 if p == "archived" else 1
            s, c = score(a)
            trial_score += w * s
            cost += w * c
            item[p] = dict(
                **describe(a, 90),
                versus={str(t): pair(a, table[baseline], t) for t in (25, 50, 75, 90)},
            )
            if p == "composed":
                item[p]["strata"] = {
                    g: describe(x, 90) for g, x in zip(GROUPS, np.split(a, 4), strict=True)
                }
        result[k] = dict(**item, points=trial_score, cost=cost)
    return dict(ledger=sha(text.encode()), trials=TOTAL, methods=result, selected=rank(result))


def main(raw, write):
    check(raw or not write, "Use all traces")
    text = extract(raw) if raw else LEDGER.read_text()
    summary = compare(text)
    emit(LEDGER, text, write)
    emit(SUMMARY, summary, write)
    for k, item in summary["methods"].items():
        print(k, [item[p]["solved"] for p in PANELS], item["points"], item["cost"])
    print("Selected", summary["selected"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    main(**vars(p.parse_args()))
