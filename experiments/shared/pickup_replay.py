"""Diagnose the timing of the 150 released Cube trajectories using the native simulator.

Retiming an already completed trajectory is an offline diagnostic only. It
uses future commands, and cannot count as a run of a deployed policy.
"""

from __future__ import annotations

import argparse
import csv
import io

import numpy as np

from .challenge import digest
from .transcript import DOCS, FITS, ROOT, check, emit, inventory, read, sha

HOME = DOCS / "pickup"
CSV = HOME / "replay.csv"
REPORT = HOME / "diagnosis.json"
KEYS = (
    "seed",
    "case",
    "variant",
    "command",
    "hit",
    "touch",
    "jaw",
    "tcp_x",
    "tcp_y",
    "tcp_z",
    "x",
    "y",
    "z",
    "distance",
)
RULES = ("original", "pairs", "pairs_capped", "fast_start")


def source(seed):
    return ROOT / "turn-public" / "cube" / str(seed) / "both_final.json"


def originals():
    registry = inventory("unified-clock")
    public = list(csv.DictReader((DOCS / "turn_return/public.csv").read_text().splitlines()))
    cases = [row for row in public if row["task"] == "cube"]
    check(len(cases) == 50, "Inputs")
    for seed in FITS:
        file = source(seed)
        check(digest(file) == registry[str(file)]["sha256"], "Original log changed")
        for i, (row, c) in enumerate(zip(read(file)["records"], cases, strict=True)):
            hit = row["first_hit"]
            u = np.asarray(row["actions"], dtype="<f4")
            check(0 < hit <= 30 and u.shape == (hit, 5) and np.abs(u).max() <= 1.000001, "Inputs")
            check(
                sha(np.pad(u, ((0, 30 - hit), (0, 0))).tobytes()) == row["actions_sha256"],
                "Actions",
            )
            check(
                hit == int(c["both_final_" + str(seed)])
                and row["episode"] == int(c["source_episode"])
                and row["start"] == int(c["start"]),
                "Task",
            )
            yield seed, i, u


def compress(u, rule):
    check(rule in RULES, "Rule")
    if rule == "original":
        return u
    pairs = np.pad(u, ((0, len(u) % 2), (0, 0))).reshape(-1, 2, u.shape[1])
    merged = pairs.sum(axis=1)
    if rule == "pairs_capped":
        merged = merged.clip(-0.8, 0.8)
    elif rule == "fast_start":
        merged = np.concatenate([merged[:5], u[10:]], axis=0)
    return merged.clip(-1, 1)


def simulate():
    from fiber import hbench as h

    from .transfer import setup

    setup()
    cases = h.load_panel("cube")
    env = h.make("cube")
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(KEYS)
    try:
        for seed, i, raw in originals():
            case = cases[i]
            for rule in RULES:
                h.setup(env, "cube", case, 42 + i)
                for t, cmd in enumerate(compress(raw, rule), 1):
                    _, _, ok, cut, info = env.step(cmd.astype(np.float64))
                    block = info["privileged/block_0_pos"]
                    gap = np.linalg.norm(case["privileged_block_0_pos"][1] - block)
                    check(not cut and bool(ok) == bool(gap < 0.04), "Native grade")
                    if rule == "original":
                        check(bool(ok) == (t == len(raw)), "First hit changed")
                    digits = [
                        info["proprio/gripper_contact"][0],
                        info["proprio/gripper_opening"][0],
                        *info["proprio/effector_pos"],
                        *block,
                        gap,
                    ]
                    writer.writerow(
                        (seed, i, rule, t, int(ok), *(f"{float(x):.10f}" for x in digits))
                    )
                    if ok:
                        break
            if i % 10 == 9:
                print("replayed", seed, i + 1, flush=True)
    finally:
        h.close_env(env)
    return output.getvalue()


def describe(vals):
    v = [x for x in vals if x is not None]
    return dict(
        count=len(v),
        quartiles=np.quantile(v, [0, 0.25, 0.5, 0.75, 1]).round(5).tolist() if v else [],
    )


def results(ledger):
    reader = csv.reader(io.StringIO(ledger))
    check(tuple(next(reader)) == KEYS, "Header")
    groups = {k: [] for k in RULES}
    public = csv.DictReader((DOCS / "turn_return/public.csv").read_text().splitlines())
    cases = [r for r in public if r["task"] == "cube"]
    check(len(cases) == 50, "Public panel")
    for s, i in ((s, i) for s in FITS for i in range(len(cases))):
        actual = int(cases[i]["both_final_" + str(s)])
        check(10 < actual <= 30, "Recorded duration")
        u = np.zeros((actual, 5), np.float32)
        for k in RULES:
            tr = []
            hit = 0
            for t in range(1, len(compress(u, k)) + 1):
                row = next(reader)
                check(len(row) == len(KEYS) and row[:4] == [str(s), str(i), k, str(t)], "Index")
                observed = list(map(float, row[5:]))
                check(np.isfinite(observed).all(), "Readout")
                tr.append(observed)
                check(
                    row[4] in ("0", "1") and bool(int(row[4])) == (observed[-1] < 0.04),
                    "Native hit",
                )
                if row[4] == "1":
                    hit = t
                    break
            if k == "original":
                check(hit == len(u), "Original receipt")
            x = np.array(tr)

            def first(mask):
                idx = np.flatnonzero(mask)
                return None if not len(idx) else int(idx[0]) + 1

            groups[k].append(
                dict(
                    hit=hit or None,
                    touch=first(x[:, 0] > 0),
                    bottom=int(np.argmin(x[:, 4])) + 1,
                    rise=first(x[:, 7] >= x[0, 7] + 0.01),
                    gap_10=float(x[min(len(x), 10) - 1, 8]) * 100,
                    gap_15=float(x[min(len(x), 15) - 1, 8]) * 100,
                )
            )
    check(next(reader, None) is None, "Excess records")
    result = {}
    for k, items in groups.items():
        result[k] = dict(
            by_15=sum(0 < (a["hit"] or 0) <= 15 for a in items),
            **{key: describe([a[key] for a in items]) for key in items[0]},
        )
    return dict(
        originals={str(s): inventory("unified-clock")[str(source(s))]["sha256"] for s in FITS},
        ledger=sha(ledger.encode()),
        policies=result,
    )


def milestones(ledger):
    """Count attempted grasps and lifts without discarding slow or failed commands."""
    groups = {}
    for row in csv.DictReader(io.StringIO(ledger)):
        if row["variant"] == "original":
            key = (row["seed"], row["case"])
            groups.setdefault(key, []).append([float(row[k]) for k in ("touch", "z", "distance")])
    check(
        len(groups) == 150 and min(map(len, groups.values())) >= 17,
        "All starts must still be observed",
    )
    return {
        str(t): dict(
            touched=sum(int(any(p[0] > 0 for p in v[:t])) for v in groups.values()),
            raised_1cm=sum(
                int(any(p[1] >= v[0][1] + 0.01 for p in v[:t])) for v in groups.values()
            ),
            median_cm=round(float(np.median([v[t - 1][2] for v in groups.values()])) * 100, 5),
        )
        for t in (5, 10, 12, 13, 15, 17)
    }


def main(mode):
    if mode == "record":
        HOME.mkdir(parents=True, exist_ok=True)
        check(not CSV.exists() and not REPORT.exists(), "Use a clean destination")
    text = CSV.read_text() if mode == "verify" else simulate()
    summary = results(text)
    print("Original progress", milestones(text))
    emit(CSV, text, mode == "record")
    emit(REPORT, summary, mode == "record")
    for k, stats in summary["policies"].items():
        print(
            k,
            stats["by_15"],
            *(
                f"{n}={v['count']}/{v['quartiles'][2] if v['count'] else None}"
                for n, v in stats.items()
                if n != "by_15"
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "record", "replay"))
    main(parser.parse_args().mode)
