"""Compare the first selected plan with every plan it competed against."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .candidates import BATCH, MOVES, OUT, WIDTH, N, filename, record, reference, validate
from .transcript import DOCS, FITS, check, emit, inventory, read, sha
from .turn_return import GROUPS, read_cases
from .uncertainty_report import LEDGER as PREVIOUS

FOLDER = DOCS / "candidates"
LEDGER = FOLDER / "outcomes.csv"
SUMMARY = FOLDER / "summary.json"
HEAD = (
    "fit",
    "case",
    "group",
    "chosen_slot",
    "chosen_time",
    "best_rank",
    "first_slot",
    "base",
    "learned",
    "round1",
    "round2",
    "round3",
    "round4",
    "feedback_time",
)
RANKS = (1, 2, 4, 8, 16, 32, 64, 128, 256, WIDTH)
SLOTS = (0, 65, 129, 257, 385, 513, 641)


def earlier():
    with PREVIOUS.open() as f:
        rows = {
            (int(r["fit"]), int(r["index"])): int(r["first"])
            for r in csv.DictReader(f)
            if (r["method"], r["step"], r["source"]) == ("plain", "5", "composed")
        }
    check(len(rows) == len(FITS) * N, "Feedback")
    return rows


def fields(s, i, kind, cost, hit, feedback):
    check(
        cost.shape == hit.shape == (WIDTH,) and hit.min() >= 0 and hit.max() <= MOVES, "Candidates"
    )
    order = np.argsort(cost, kind="stable")
    ok = hit > 0
    win = np.flatnonzero(ok)
    sorted_win = np.flatnonzero(ok[order])
    rank = 0 if not len(win) else int(sorted_win[0] + 1)
    first = 0 if not len(win) else int(win[0] + 1)
    q = int(order[0])
    return (
        s,
        i,
        kind,
        q + 1,
        int(hit[q]),
        rank,
        first,
        *(int(ok[l:r].sum()) for l, r in zip(SLOTS[:-1], SLOTS[1:], strict=True)),
        feedback,
    )


def extract(raw):
    registry = inventory("unified-options")
    prior = inventory("unified-uncertainty")
    used = set()
    source, sig = read_cases("practice")
    prev = earlier()
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(HEAD)
    for s in FITS:
        ref = reference(s)
        h = prior[str(ref)]["sha256"]
        check(sha(ref.read_bytes()) == h, "Committed prefix")
        originals = read(ref)["records"]
        for j in range(N // BATCH):
            root = raw / filename(s, j)
            trace, actual, proof = (root / q for q in ("plans.npz", "actual.npz", "receipt.json"))
            for p in (trace, actual, proof):
                name = str(OUT / p.relative_to(raw))
                check(
                    name not in used and sha(p.read_bytes()) == registry[name]["sha256"],
                    "Integrity",
                )
                used.add(name)
            check(read(proof) == record(sig, s, j, h, trace, actual), "Source")
            with np.load(trace, allow_pickle=False) as f:
                data = dict(f)
            validate(data, originals, j)
            with np.load(actual, allow_pickle=False) as f:
                times, errors = f["first"], f["last"]
            check(times.dtype == np.uint8 and times.shape == (BATCH, WIDTH), "Outcome")
            check(
                errors.shape == (BATCH, WIDTH, 3)
                and np.isfinite(errors).all()
                and errors.min() >= 0
                and errors[..., 2].max() <= 180,
                "Simulator errors",
            )
            # Errors in the archive are rounded to float32. A definite terminal
            # hit must have triggered a success during this 25-command replay.
            certain = (np.hypot(errors[..., 0], errors[..., 1]) < 19.9999) & (
                errors[..., 2] < 19.9999
            )
            check(np.all(times[certain] > 0), "Terminal successes")
            for t in range(BATCH):
                i = j * BATCH + t
                writer.writerow(
                    fields(s, i, source[i]["kind"], data["score"][t], times[t], prev[s, i])
                )
    check(used == set(registry), "Unexpected file")
    return text.getvalue()


def decode(text):
    reader = csv.reader(io.StringIO(text))
    check(tuple(next(reader)) == HEAD, "Columns")
    prev = earlier()
    source, _ = read_cases("practice")
    values = []
    for s in FITS:
        for i, c in enumerate(source):
            seed, index, kind, *digits = next(reader)
            check((int(seed), int(index), kind) == (s, i, c["kind"]), "Order")
            row = list(map(int, digits))
            chosen, hit, rank, first, *counts, feedback = row
            check(
                1 <= chosen <= WIDTH
                and 0 <= hit <= MOVES
                and 0 <= rank <= WIDTH
                and 0 <= first <= WIDTH,
                "Range",
            )
            check(feedback == prev[s, i], "Earlier hit")
            check(
                (rank == 1) == bool(hit) and bool(first) == bool(rank) == bool(sum(counts)),
                "Winner",
            )
            check(
                len(counts) == 6
                and all(0 <= v <= k for v, k in zip(counts, np.diff(SLOTS), strict=True)),
                "Groups",
            )
            if first:
                j = int(np.flatnonzero(counts)[0])
                check(
                    SLOTS[j] < first <= SLOTS[j + 1] and rank + sum(counts) <= WIDTH + 1,
                    "First solved",
                )
            if hit:
                check(
                    chosen >= first and counts[np.searchsorted(SLOTS, chosen) - 1] > 0,
                    "Selected slot",
                )
            values.append(row)
    check(next(reader, None) is None, "Unexpected trial")
    return np.array(values, int).reshape(len(FITS), N, -1)


def describe(x):
    q = x.reshape(-1, x.shape[-1])
    winner = q[:, 1] > 0
    rank, first = q[:, 2], q[:, 3]
    found = rank > 0
    feedback = (q[:, -1] > 0) & (q[:, -1] <= MOVES)
    a, b = q[:, 4] > 0, q[:, 5] > 0
    return dict(
        searches=len(q),
        total=len(q) * WIDTH,
        successful=int(q[:, 4:-1].sum()),
        selected=int(winner.sum()),
        by_rank={str(t): int(((rank > 0) & (rank <= t)).sum()) for t in RANKS},
        by_slot={str(t): int(((first > 0) & (first <= t)).sum()) for t in SLOTS[1:]},
        first_group_only=int((a & ~b).sum()),
        learned_only=int((~a & b).sum()),
        both=int((a & b).sum()),
        neither=int((~a & ~b).sum()),
        no_path=int((~found).sum()),
        missed_choice=int((found & ~winner).sum()),
        feedback=int(feedback.sum()),
        feedback_only=int((feedback & ~winner).sum()),
        committed_only=int((winner & ~feedback).sum()),
        new_path=int((feedback & ~found).sum()),
        nonchosen_after_feedback=int((found & ~feedback).sum()),
    )


def report(text):
    a = decode(text)
    return dict(
        ledger=sha(text.encode()),
        all=describe(a),
        by_fit={str(s): describe(x) for s, x in zip(FITS, a, strict=True)},
        groups={k: describe(x) for k, x in zip(GROUPS, np.split(a, 4, axis=1), strict=True)},
    )


def main(raw, write):
    check(raw or not write, "Need the simulations and options")
    text = extract(raw) if raw else LEDGER.read_text()
    result = report(text)
    emit(LEDGER, text, write)
    emit(SUMMARY, result, write)
    print(result["all"])
    for label, values in result["groups"].items():
        print(
            label,
            values["selected"],
            values["missed_choice"],
            values["no_path"],
            values["feedback"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    main(**vars(p.parse_args()))
