"""Check every second pilot, reusing the exact original comparison rows."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from experiments.tempo.statistics import intervals
from experiments.transfer.records import read, require, sha, write

from .compatible import CHECKS
from .compatible_dev import FOLDER, OPTIONS
from .model import MEMORY
from .pilot_report import COLS, comparison, decode, inspect
from .reuse_pilot import COUNT, GROUPS, LEVELS, LEVELS_USED, STEPS, counter, pilot, sample
from .reuse_report import GRID, OUT, identical, memory_audit
from .reuse_report import OPTIONS as PREVIOUS
from .surface import load

DOC = Path("benchmarks/slip/compatible")
LEDGER = Path("benchmarks/artifacts/slip-compatible.json")
PAIRS = (
    *((a, "reset") for a in OPTIONS),
    *((a, a + "_wrong") for a in CHECKS),
    ("agree", "late"),
    ("agree_wrong", "late_wrong"),
    ("agree", "fade"),
    ("agree_wrong", "fade_wrong"),
    ("agree", "carry"),
    ("agree_wrong", "carry_wrong"),
    ("agree", "hint"),
    ("agree_wrong", "hint_wrong"),
)


def verify_memory(d, style):
    if style not in CHECKS:
        return memory_audit(d, style)
    prior, log = d["prior"], d["history"]
    require(
        prior.shape == (COUNT, MEMORY + 1) and log.shape == (COUNT, STEPS, 3), "Memory dimensions"
    )
    require(np.isfinite(prior).all() and np.isfinite(log).all(), "Nonfinite summaries")
    w, s, seen = log.transpose(2, 0, 1)
    require((seen[:, 0] == 0).all() and (np.diff(seen, axis=1) >= 0).all(), "Observation weight")
    require((np.abs(s) < 1.00001).all() and (s[:, 0] == 0).all(), "Cosine")
    cap = 4.0 / np.maximum(4.0, prior[:, -1:])
    fraction = np.clip(2.0 * seen, 0.0, 1.0)
    target = fraction if style == "late" else fraction / (1.0 + np.exp(-12.0 * (s - 0.38)))
    if style == "hint":
        target = target + 0.1 * (1.0 - fraction)
    require(np.allclose(w, cap * target, rtol=1.0e-5, atol=1.0e-6), "Compatibility")


def collect(folder):
    stream = io.StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(COLS)
    specs, tasks = sample()
    files = read(LEDGER)["files"]
    used = set()
    for j, (spec, cases) in enumerate(zip(specs, tasks, strict=True)):
        ref = pilot(LEVELS_USED[0], j)
        cache = {}
        for arm in OPTIONS:
            for i in LEVELS_USED:
                mu = LEVELS[i]
                p = Path(arm) / f"level{i}/pair{j:03d}.npz"
                key = str(FOLDER / p)
                used.add(key)
                require(sha(folder / p) == files[key]["sha256"], "Checksum")
                d = load(folder / p)
                style = arm.removesuffix("_wrong")
                first, last = inspect(
                    d, mu, spec, cases, ref, None if style == "hint" else ref["actions"]
                )
                verify_memory(d, style)
                source = counter(i) if arm.endswith("_wrong") else i
                identical(cache, ("donor", source), d["prior"])
                identical(cache, (style, source), d["actions"][:, 0])
                for k in range(COUNT):
                    w.writerow([j, k, 0, arm, mu, first[k], last[k]])
    require(set(files) == used, "Trace coverage")
    return stream.getvalue()


def grade(text):
    new = decode(text, GROUPS, OPTIONS, GRID, (0,))
    old = decode((OUT / "attempts.csv").read_text(), GROUPS, PREVIOUS, GRID, (0,))
    data = {**old, **new}
    half = GROUPS // 2
    linked = {k: np.stack((v[:half], v[half:]), 1) for k, v in data.items()}
    table = {
        k: dict(solved=int(a.sum()), n=int(a.size), levels=a.sum((0, 1, 3)).tolist())
        for k, a in data.items()
    }
    contrasts = {}
    values = []
    for u, v in PAIRS:
        item, shift = comparison(linked[u], linked[v])
        values.append(100.0 * shift)
        contrasts[u + "__" + v] = item
    ci = intervals(np.stack(values, 1), [0.95] * len(values), 20000, 155398)
    for row, interval in zip(contrasts.values(), ci, strict=True):
        row["interval95_pp"] = interval
    return dict(
        new_attempts=sum(a.size for a in new.values()),
        old_attempts=sum(a.size for a in old.values()),
        prior=sha(OUT / "attempts.csv"),
        scores=table,
        contrasts=contrasts,
    )


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("--traces", type=Path)
    c.add_argument("--write", action="store_true")
    a = c.parse_args()
    file = DOC / "attempts.csv"
    report = DOC / "summary.json"
    text = collect(a.traces) if a.traces else file.read_text()
    result = grade(text)
    if a.write:
        require(a.traces is not None, "Traces required")
        DOC.mkdir(exist_ok=True, parents=True)
        with file.open("x") as f:
            f.write(text)
        write(report, result)
    require(read(report) == result and file.read_text() == text, "Different records")
    for arm in ("reset", *OPTIONS):
        row = result["scores"][arm]
        print(arm, row["solved"], row["levels"])
