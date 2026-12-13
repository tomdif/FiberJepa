"""Compare Direct action clocks using all original generated pairs."""

from __future__ import annotations

import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path

import numpy as np

from .challenge import FITS, digest, draws, filename, lock, raw_config
from .confirm_report import CSV, RESULT, SOURCE_NAME
from .confirm_report import OUT as ORIGINAL
from .sampling import DIR
from .short_direct import OUT, PANEL, settings
from .transcript import ROOT, check, check_trial, counts, emit, inventory, read, sha

RECORD = DIR / "direct.csv"
SUMMARY = DIR / "direct.json"
FIELDS = "index group fit feedback direct compared prefix_max maximum".split()


def extract(root):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(FIELDS)
    data, key = lock()
    cases = draws()[PANEL]
    old = inventory(SOURCE_NAME)
    new = inventory("shared-direct")
    observed = set()
    for s in FITS:
        earlier = ORIGINAL / filename(PANEL, s, "e5")
        latest = OUT / f"{s}.json"
        proof = latest.with_suffix(".verified.json")
        for f, source in ((earlier, old), (latest, new), (proof, new)):
            check(digest(root / f.relative_to(ROOT)) == source[str(f)]["sha256"], "Command file")
        observed.update([str(latest), str(proof)])
        a, b, receipt = (read(root / f.relative_to(ROOT)) for f in (earlier, latest, proof))
        check(
            a["config"] == raw_config(data, key, PANEL, s, "e5")
            and b["config"] == settings(data, key, s),
            "Actor",
        )
        for obj in (a, b):
            check(counts([r["first_hit"] for r in obj["records"]]) == obj["summary"], "Outcomes")
        tape = b["records"]
        expected = dict(
            records=len(cases),
            file=new[str(latest)]["sha256"],
            lock=key,
            commands=sha(b"".join(bytes.fromhex(x["actions_sha256"]) for x in tape)),
        )
        check(receipt == expected, "Receipt")
        for case, first, second in zip(cases, a["records"], tape, strict=True):
            for rec in (first, second):
                check(
                    check_trial(rec, "pusht", bound=False)[:3]
                    == tuple(case[k] for k in ("row", "episode", "start")),
                    "Case",
                )
            x, y = (np.asarray(v["actions"], np.float32) for v in (first, second))
            n = min(len(x), len(y), 5)
            writer.writerow(
                [
                    case["index"],
                    case["group"],
                    s,
                    first["first_hit"],
                    second["first_hit"],
                    n,
                    float(np.abs(x[:n] - y[:n]).max()),
                    float(np.abs(y).max()),
                ]
            )
    check(set(new) == observed, "Incomplete result")
    return output.getvalue()


def record(table):
    a, b, n, d, m = np.asarray(table).T
    out = dict(
        checked=int(n.sum()),
        prefix_changed=int((d > 0).sum()),
        prefix_peak=float(d.max()),
        above=int((m > 1.000001).sum()),
        maximum=float(m.max()),
    )
    for name, f in (("feedback", a), ("direct", b)):
        out[name] = counts(f)
    for t in (25, 50):
        x = (0 < a) & (a <= t)
        y = (0 < b) & (b <= t)
        out[str(t)] = dict(direct_gains=int((y & ~x).sum()), direct_losses=int((x & ~y).sum()))
    return out


def summary(text):
    check(digest(CSV) == read(RESULT)["ledger"], "Previous results")
    old = [r for r in csv.DictReader(io.StringIO(CSV.read_text())) if r["panel"] == PANEL]
    rows = csv.DictReader(io.StringIO(text))
    check(rows.fieldnames == FIELDS and len(old) == 1024, "Columns or size")
    groups = defaultdict(list)
    for s in FITS:
        for case in old:
            row = next(rows)
            check(
                [row[k] for k in FIELDS[:4]]
                == [case["index"], case["group"], str(s), case[f"e5_{s}"]],
                "Case order",
            )
            a, b, n = [int(row[k]) for k in FIELDS[3:6]]
            d, m = [float(row[k]) for k in FIELDS[6:]]
            check(
                0 <= b <= 50
                and n == min(5, a or 50, b or 50)
                and 0 <= d < np.inf
                and 0 <= m < np.inf,
                "Measurements",
            )
            for label in ("all", row["group"], f"fit_{s}"):
                groups[label].append((a, b, n, d, m))
    check(next(rows, None) is None, "Extra row")
    return dict(
        original=digest(CSV),
        ledger=sha(text.encode()),
        program=digest(__file__),
        groups={label: record(v) for label, v in groups.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    check(a.raw or not a.write, "Raw data required")
    text = extract(a.raw) if a.raw else RECORD.read_text()
    data = summary(text)
    emit(RECORD, text, a.write)
    emit(SUMMARY, data, a.write)
    for group, values in data["groups"].items():
        print(
            group,
            values["checked"],
            values["prefix_changed"],
            values["prefix_peak"],
            values["maximum"],
            values["above"],
            values["feedback"]["by"]["25"],
            values["feedback"]["solved"],
            values["direct"]["by"]["25"],
            values["direct"]["solved"],
        )
