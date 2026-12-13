"""Compute paired results from the full confirmation ledger.

Rebuild from every raw action and replay receipt with --raw
results/shared/confirmation. No subsets may be graded in isolation.
"""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .arrangements import GROUPS
from .challenge import (
    ALL,
    BOOTSTRAP,
    CONFIDENCE,
    DRAWS_COUNT,
    FITS,
    INTERNAL,
    OUT,
    PRIMARY,
    SIZES,
    SOURCE,
    TOTAL,
    arms,
    digest,
    draws,
    filename,
    grid,
    lock,
    raw_config,
)
from .sampling import DIR
from .transcript import check, check_trial, counts, emit, inventory, read, sha

SOURCE_NAME = "shared-confirmation"
KEY = ("panel", "task", "index", "group", "row", "episode", "start", "family", "seen")
CSV = DIR / "outcomes.csv"
RESULT = DIR / "summary.json"
RESERVE = tuple(p for p in SOURCE if p.startswith("reserve_"))


def audit(root, table, data, key, files):
    """Recheck an entire public archive. Reject missing or unplanned files."""
    use = {str(OUT / filename(*k)) for k in grid()}
    proofs = {str(Path(p).with_suffix(".verified.json")) for p in use}
    check(use | proofs == set(files), "Unexpected records")
    check(all((root / Path(f).relative_to(OUT)).is_file() for f in files), "Incomplete collection")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([*KEY, *[f"{a}_{s}" for a in ALL for s in FITS]])
    high = dict(above=0, max_abs=0.0)
    observed = 0
    before = dict(different=0, max_abs=0.0, checked=0)
    for panel in SOURCE:
        ids = table[panel]
        values = {}
        prefix = {}
        for seed in FITS:
            for rule in arms(panel):
                rel = filename(panel, seed, rule)
                trial = root / rel
                proof = trial.with_suffix(".verified.json")
                for file in (trial, proof):
                    check(
                        digest(file) == files[str(OUT / file.relative_to(root))]["sha256"],
                        "Trace hash",
                    )
                result = read(trial)
                check(
                    result["config"] == raw_config(data, key, panel, seed, rule),
                    "Changed model or protocol",
                )
                first = []
                cmds = []
                for i, (item, expected) in enumerate(zip(result["records"], ids, strict=True)):
                    r, e, t, hit = check_trial(item, SOURCE[panel], bound=rule != "e5")
                    check(
                        (r, e, t) == tuple(expected[k] for k in ("row", "episode", "start")),
                        "Draw alignment",
                    )
                    first.append(hit)
                    cmds.append(bytes.fromhex(item["actions_sha256"]))
                    if rule == "e5":
                        maximum = float(np.abs(item["actions"]).max())
                        high["above"] += int(maximum > 1.000001)
                        high["max_abs"] = max(high["max_abs"], maximum)
                    if rule == "shared":
                        prefix[i] = np.asarray(item["actions"][:35], np.float32)
                    elif rule == "no_late":
                        a, b = prefix[i], np.asarray(item["actions"][:35], np.float32)
                        n = min(len(a), len(b))
                        diff = float(abs(a[:n] - b[:n]).max())
                        before["checked"] += 1
                        before["different"] += int(diff > 0 or len(a) != len(b))
                        before["max_abs"] = max(before["max_abs"], diff)
                check(counts(first) == result["summary"], "Run summary")
                stamp = dict(
                    records=len(first), file=digest(trial), lock=key, commands=sha(b"".join(cmds))
                )
                check(stamp == read(proof), "Replay receipt")
                values[rule, seed] = first
                observed += len(first)
        for i, r in enumerate(ids):
            writer.writerow(
                [
                    *[r[k] for k in KEY],
                    *[values[a, s][i] if (a, s) in values else "" for a in ALL for s in FITS],
                ]
            )
    check(observed == TOTAL, "Expected trial count")
    return out.getvalue(), dict(e5=high, matching_first_35=before, replayed=observed)


def decode(text, table):
    reader = csv.DictReader(io.StringIO(text))
    check(reader.fieldnames == [*KEY, *[f"{a}_{s}" for a in ALL for s in FITS]], "Columns")
    arrays = {}
    for p in SOURCE:
        records = [next(reader) for _ in table[p]]
        for r, d in zip(records, table[p], strict=True):
            check(all(r[k] == str(d[k]) for k in KEY), "Schedule")
            if p != "generated":
                check(all(r[f"e5_{s}"] == "" for s in FITS), "Archive reference")
        data = {a: np.array([[int(r[f"{a}_{s}"]) for s in FITS] for r in records]) for a in arms(p)}
        check(all(v.min() >= 0 and v.max() <= 50 for v in data.values()), "Invalid first hit")
        arrays[p] = data
    check(next(reader, None) is None, "Unexpected attempts")
    check(sum(v.size for group in arrays.values() for v in group.values()) == TOTAL, "Trial count")
    return arrays


def panels(values, table):
    result = dict(values)
    result["reserve"] = {a: np.vstack([values[k][a] for k in RESERVE]) for a in INTERNAL}
    for p, tests in (
        (
            "later",
            {"fresh": "neither", "development_reset": "development", "training_reset": "training"},
        ),
        ("elbow", {"ordinary_arm": "random", "extreme": "extreme"}),
        ("lifting", {"ordinary_cube": "random", "lift": "lift"}),
        ("generated", {k: k for k in GROUPS}),
    ):
        for name, label in tests.items():
            mask = [r["seen" if p == "later" else "group"] == label for r in table[p]]
            check(any(mask), "Empty stratum")
            result[name] = {k: v[mask] for k, v in values[p].items()}
    return result


def record(a):
    check(a.ndim == 2 and a.shape[1] == len(FITS), "Expected repeated fits")

    def measure(first):
        z = counts(first)
        return {**z, "by": np.bincount(first, minlength=51)[1:].cumsum().tolist()}

    return dict(
        **measure(a.reshape(-1)), by_fit={str(k): measure(a[:, j]) for j, k in enumerate(FITS)}
    )


def paired(a, b):
    check(a.shape == b.shape, "Unequal paired outcomes")

    def result(t):
        u = (a > 0) & (a <= t)
        v = (b > 0) & (b <= t)
        win = int((u & ~v).sum())
        loss = int((v & ~u).sum())
        return dict(wins=win, losses=loss, pp=round(100 * (win - loss) / u.size, 7))

    return dict(by50=result(50), by25=result(25))


def resample(changes, group, rng, n):
    """Resample whole families, estimating the size-weighted difference.

    Each row contains the sum of paired binary differences over the three
    fits. Collapse families with identical sufficient statistics so that a
    multinomial draw gives the exact same law as drawing one ID at a time.
    """
    check(len(group) == len(changes) > 0, "Group membership")
    _, index, num = np.unique(group, return_inverse=True, return_counts=True)
    scores = np.zeros((len(num), changes.shape[1]), dtype=np.int64)
    np.add.at(scores, index.reshape(-1), changes)
    grouped = np.column_stack((num * len(FITS), scores))
    unique, count = np.unique(grouped, axis=0, return_counts=True)
    prob = count / len(num)
    draws = np.empty((n, changes.shape[1]))
    for start in range(0, n, 4096):
        sample = rng.multinomial(len(num), prob, size=min(4096, n - start)) @ unique
        draws[start : start + len(sample)] = 100 * sample[:, 1:] / sample[:, :1]
    return draws


def estimate(tables, ids, n=DRAWS_COUNT):
    rng = np.random.default_rng(BOOTSTRAP)
    tests = []
    for panel in dict.fromkeys(k for k, _ in PRIMARY):
        labels = [v for k, v in PRIMARY if panel == k]
        if panel == "reserve":
            strata = RESERVE
        elif panel == "generated":
            strata = GROUPS
        else:
            strata = (panel,)
        simulated = []
        for stratum in strata:
            a = tables[stratum]
            if stratum in SOURCE:
                group = [r["family"] for r in ids[stratum]]
            else:
                group = np.arange(len(a["shared"]))
            u = (a["shared"] > 0).sum(1)
            diffs = np.column_stack([u - (a[k] > 0).sum(1) for k in labels])
            simulated.append(resample(diffs, group, rng, n))
        means = np.mean(simulated, axis=0)
        for i, name in enumerate(labels):
            x = means[:, i]
            tail = (1 - CONFIDENCE) / 2
            ci = np.quantile(x, [tail, 1 - tail])
            row = paired(tables[panel]["shared"], tables[panel][name])["by50"]
            tests.append(
                dict(
                    panel=panel,
                    control=name,
                    **row,
                    interval_pp=np.round(ci, 7).tolist(),
                    interval95_pp=np.quantile(x, [0.025, 0.975]).round(7).tolist(),
                    supported=bool(ci[0] > 0),
                )
            )
    tests.sort(key=lambda z: PRIMARY.index((z["panel"], z["control"])))
    check([(z["panel"], z["control"]) for z in tests] == list(PRIMARY), "Contrast order")
    return tests


def results(text, table, evidence, key, n=DRAWS_COUNT):
    values = decode(text, table)
    groups = panels(values, table)
    saved = {}
    for k, v in groups.items():
        saved[k] = dict(
            cases=len(v["shared"]),
            arms={a: record(first) for a, first in v.items()},
            versus={a: paired(v["shared"], first) for a, first in v.items() if a != "shared"},
        )
    return dict(
        lock=key,
        trials=TOTAL,
        ledger=sha(text.encode()),
        evidence=evidence,
        primary=estimate(groups, table, n),
        panels=saved,
    )


def main(raw=None, write=False):
    check(not write or raw is not None, "Raw data required")
    data, key = lock()
    table = draws()
    files = inventory(SOURCE_NAME)
    if raw:
        text, evidence = audit(raw, table, data, key, files)
    else:
        text = CSV.read_text()
        evidence = read(RESULT)["evidence"]
    check(
        evidence["replayed"] == TOTAL
        and evidence["matching_first_35"]["checked"] == sum(SIZES.values()) * len(FITS),
        "Replay totals",
    )
    output = results(text, table, evidence, key)
    emit(CSV, text, write)
    emit(RESULT, output, write)
    print(TOTAL, "registered rollouts", evidence)
    for row in output["primary"]:
        print(
            row["panel"], row["control"], row["pp"], row["interval_pp"], row["wins"], row["losses"]
        )
    for label in (
        "reserve",
        "later",
        "fresh",
        "generated",
        "ordinary_arm",
        "extreme",
        "ordinary_cube",
        "lift",
    ):
        conf = output["panels"][label]["arms"]
        print(
            label,
            *[
                (a, v["solved"], v["cases"])
                for a, v in conf.items()
                if a in ("shared", "paths", "e5")
            ],
        )


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("--raw", type=Path)
    c.add_argument("--write", action="store_true")
    main(**vars(c.parse_args()))
