"""Report repeated late corrections with the same visual observations through step 35."""

from __future__ import annotations

import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path

import numpy as np

from .paired_frames import (
    BATCH,
    DIR,
    FITS,
    METHODS,
    OUT,
    PANELS,
    STEP,
    TIME,
    TOTAL,
    compare,
    config,
    digest,
    draws,
    lock,
    proof,
)
from .prefix_audit import LEDGER as ORIGINAL
from .prefix_audit import SUMMARY as PREVIOUS
from .transcript import check, emit, inventory, read, sha

TABLE = DIR / "paired.csv"
REPORT = DIR / "paired.json"
HEADER = (
    "panel group index fit shared no_late first_difference frames changed pixels peak total".split()
)


def visual(result):
    cases = list(zip(*(result["records"][k] for k in METHODS), strict=True))
    size = len(cases)
    trace = [[] for _ in cases]
    for i, group in zip(range(0, size, BATCH), result["comparisons"], strict=True):
        blocks = cases[i : i + BATCH]
        observed = [
            t
            for t in range(0, TIME + 1, STEP)
            if any((r[0]["first_hit"] or 50) > t for r in blocks)
        ]
        for t, entry in zip(observed, group, strict=True):
            check(
                entry["time"] == t and len(entry["history"]) == len(entry["goal"]) == 64,
                "Input stream",
            )
            ids = [i + j for j, row in enumerate(blocks) if (row[0]["first_hit"] or 50) > t]
            for ix, frame in zip(ids, entry["frames"], strict=True):
                changed = frame["first"] != frame["second"]
                n, peak, total = [frame[k] for k in ("pixels", "peak", "total")]
                check(
                    0 <= peak <= 255 and 0 <= n <= 224**2 and max(n, peak) <= total <= 3 * n * peak,
                    "Pixel totals",
                )
                check((n > 0) == changed and (t or not changed), "Frame hashes")
                trace[ix].append((int(changed), n, peak, total))
    for row, frames in zip(cases, trace, strict=True):
        count, n, p, total = zip(*frames, strict=True)
        yield [
            *[v["first_hit"] for v in row],
            compare(row),
            len(frames),
            sum(count),
            sum(n),
            max(p),
            sum(total),
        ]


def extract(root):
    files = inventory("shared-paired")
    data, key = lock()
    table = draws()
    output = io.StringIO()
    w = csv.writer(output, lineterminator="\n")
    w.writerow(HEADER)
    seen = set()
    for panel in PANELS:
        for s in FITS:
            path = Path(panel) / f"{s}.json"
            receipt = path.with_suffix(".verified.json")
            for f in (path, receipt):
                label = str(OUT / f)
                check(files[label]["sha256"] == digest(root / f), "Unmatched archive")
                seen.add(label)
            payload = read(root / path)
            cfg = config(panel, s, data, key)
            check(proof(payload, root / path, cfg, table[panel]) == read(root / receipt), "Receipt")
            for row, measure in zip(table[panel], visual(payload), strict=True):
                w.writerow([panel, row["group"], row["index"], s, *measure])
    check(seen == set(files), "Unexpected file")
    return output.getvalue()


def stats(rows):
    a, b, d, n, c, p, v, q, old_a, old_b = np.array(rows, dtype=np.int64).T
    return dict(
        attempts=len(a) * 2,
        frames=int(n.sum()),
        rendered=int(n.sum() - len(a)),
        different=int(c.sum()),
        pairs_changed=int((c > 0).sum()),
        pixels=int(p.sum()),
        peak=int(v.max()),
        total=int(q.sum()),
        first=int(d[d > 0].min()) if (d > 0).any() else 0,
        prior=[int((x > 0).sum()) for x in (old_a, old_b)],
        solved=[int((x > 0).sum()) for x in (a, b)],
        by35=int(((a > 0) & (a <= TIME)).sum()),
        altered_hits=[int((x != y).sum()) for x, y in ((a, old_a), (b, old_b))],
        gains=int(((a > 0) & (b == 0)).sum()),
        losses=int(((b > 0) & (a == 0)).sum()),
    )


def report(text):
    check(digest(ORIGINAL) == read(PREVIOUS)["ledger"], "Original ledger")
    entries = csv.DictReader(io.StringIO(text))
    check(entries.fieldnames == HEADER, "Column names")
    groups = defaultdict(list)
    for old in csv.DictReader(io.StringIO(ORIGINAL.read_text())):
        p = old["panel"]
        if p not in PANELS:
            continue
        row = next(entries)
        check(all(row[k] == old[k] for k in HEADER[:4]), "Inputs")
        record = [int(row[k]) for k in HEADER[4:]]
        a, b, d, n, c, pixels, peak, total = record
        check(
            0 <= a <= 50 and 0 <= b <= 50 and (d == 0 or TIME < d <= min(a or 50, b or 50)), "Hits"
        )
        check((a == b or d) and n == min(8, ((a or 50) + 4) // 5) and 0 <= c < n, "Prefix")
        check(
            0 <= peak <= 255
            and 0 <= pixels <= c * 224**2
            and max(peak, pixels) <= total <= pixels * peak * 3
            and (pixels > 0) == (c > 0),
            "Renderer",
        )
        record.extend([int(old[k]) for k in METHODS])
        for label in (p, "all", p + "_" + row["group"]):
            groups[label].append(record)
    check(next(entries, None) is None and len(groups["all"]) * 2 == TOTAL, "Incomplete")
    return dict(
        prefix=digest(ORIGINAL),
        ledger=sha(text.encode()),
        groups={k: stats(v) for k, v in groups.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    check(a.raw or not a.write, "Raw data required")
    text = extract(a.raw) if a.raw else TABLE.read_text()
    result = report(text)
    emit(TABLE, text, a.write)
    emit(REPORT, result, a.write)
    print(result["groups"]["all"])
    print(result["groups"]["elbow_extreme"])
