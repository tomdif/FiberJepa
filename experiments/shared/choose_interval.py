"""Choose a ten-command controller with equal weight per practice domain."""

import argparse
import csv
import io
from copy import deepcopy
from pathlib import Path

import numpy as np

from fiber.interval import TRIALS

from .deadline_report import COLUMNS, IDENTITY
from .exploration import trial
from .interval import METHODS, OUT
from .transcript import DOCS, FITS, check, emit, inventory, read, sha
from .transfer import PUSH, ROOM, STEPS
from .transfer_lock import draws, lock
from .transfer_report import describe

FOLDER = DOCS / "interval"
LEDGER = FOLDER / "practice.csv"
DECISION = FOLDER / "selection.json"
TOTAL = 8064


def metadata(policies, method):
    """Derive the full expected configuration from the earlier registration."""
    check(method in METHODS, "Unknown variant")
    d = deepcopy(policies["short" if method in TRIALS else "unified"])
    if method == "held_frame":
        d.update(commit=10, observations="hold current image for second block")
    elif method in TRIALS:
        spec = TRIALS[method]
        d.update(
            commit=10,
            phases=list(spec.stages),
            model="Unified with ten-command observations",
            midpoint="predicted" if spec.predict else "previous",
            padding="zero after a final five-action plan",
        )
        clock = [h for n in spec.stages for h in (n, max(n - 1, 1))]
        d["rule"]["horizons"] = clock
        d["extension"]["schedule"] = clock
    return d


def extract(raw):
    manifest = inventory("unified-interval")
    reg, _ = lock()
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(COLUMNS)
    seen = set()
    for p in STEPS:
        cases = draws(p, True)
        source = (FOLDER.parent / "transfer" / f"practice-{p}.csv").read_bytes()
        for s in FITS:
            for k in METHODS:
                rel = Path(p) / str(s) / (k + ".json")
                seen.add(str(OUT / rel))
                check(sha((raw / rel).read_bytes()) == manifest[str(OUT / rel)]["sha256"], "Source")
                trace = read(raw / rel)
                cfg = reg["panels"][p].copy()
                del cfg["task"]
                policy = metadata(reg["policies"][str(s)], k)
                cfg.update(policy=policy, variant=k, source=sha(source), commit=policy["commit"])
                check(trace["config"] == cfg, "Practice policy or inputs")
                for r, c in zip(trace["records"], cases, strict=True):
                    check(all(c[x] == r[x] for x in ("row", "episode", "start")), "Changed task")
                    w.writerow([p, k, s, *(c[x] for x in IDENTITY), trial(r, 2, STEPS[p])])
    check(seen == set(manifest), "Full practice grid")
    return text.getvalue()


def parse(text, names, lookup, total):
    rows = csv.DictReader(io.StringIO(text))
    check(tuple(rows.fieldnames) == COLUMNS, "Ledger header")
    out = {}
    count = 0
    for p in STEPS:
        q = lookup(p)
        out[p] = {k: np.empty((len(q), len(FITS)), int) for k in names}
        for j, s in enumerate(FITS):
            for k in names:
                for i, c in enumerate(q):
                    r = next(rows)
                    check((r["panel"], int(r["seed"]), r["method"]) == (p, s, k), "Trial identity")
                    check(all(int(r[x]) == c[x] for x in IDENTITY), "Case")
                    first = int(r["first"])
                    check(0 <= first <= STEPS[p], "Deadline")
                    out[p][k][i, j] = first
                    count += 1
    check(count == total and next(rows, None) is None, "Trial count")
    return out


def rank(push, room):
    ok, crossed = push > 0, room > 0
    pts = int(ok.sum() + 2 * crossed.sum())
    cost = int(7 * np.where(ok, push, 90).sum() + 6 * np.where(crossed, room, 210).sum())
    return dict(points=pts, cost=cost)


def choose(table):
    return min(TRIALS, key=lambda k: (-table[k]["points"], table[k]["cost"], k))


def compare(text):
    out = parse(text, METHODS, lambda p: draws(p, True), TOTAL)
    table = {}
    for k in METHODS:
        score = rank(out[PUSH][k], out[ROOM][k])
        for p in STEPS:
            d = describe(out[p][k], STEPS[p])
            d.pop("by_command")
            score[p] = d
        table[k] = score
    selected = choose(table)
    other = selected.removesuffix("_raw") if selected.endswith("_raw") else selected + "_raw"
    check(TRIALS[other].stages == TRIALS[selected].stages, "Clock mismatch")
    return dict(
        ledger=sha(text.encode()), trials=TOTAL, methods=table, selected=selected, other=other
    )


def main(raw, write):
    check(raw is not None or not write, "Raw data required for production")
    text = extract(raw) if raw is not None else LEDGER.read_text()
    result = compare(text)
    emit(LEDGER, text, write)
    emit(DECISION, result, write)
    for k, v in result["methods"].items():
        print(k, v[PUSH]["solved"], v[ROOM]["solved"], v["points"], v["cost"])
    print("Selected", result["selected"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--write", action="store_true")
    main(**vars(parser.parse_args()))
