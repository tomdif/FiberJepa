"""Audit exact episode-reset reuse. No control policy is imported or evaluated."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .transcript import DOCS, EVAL, TASKS, check, emit, inventory, read, sha

RESULT = DOCS / "families.json"
KEYS = dict(tworoom=["proprio"], pusht=["state"], cube=["qpos", "qvel"], reacher=["qpos", "qvel"])


def families(values):
    """Define groups by exact equality of recorded initial vectors."""
    check(values.ndim == 2 and np.isfinite(values).all(), "Missing or invalid initial states")
    _, group, counts = np.unique(values, axis=0, return_inverse=True, return_counts=True)
    return group.reshape(-1), counts


def describe(group, training, cases):
    training = np.unique(training)
    cases = np.asarray(cases)
    in_training = np.isin(group[cases], group[training])
    return dict(
        training_episodes=len(training),
        training_families=len(np.unique(group[training])),
        draws=len(cases),
        episodes=len(np.unique(cases)),
        families=len(np.unique(group[cases])),
        draws_in_training=int(np.isin(cases, training).sum()),
        draws_with_training_reset=int(in_training.sum()),
        families_outside_training=len(np.unique(group[cases[~in_training]])),
    )


def push_families(db, group, train):
    from fiber.data import Episodes
    from fiber.push_panels import prospective

    from .develop import spec, starts
    from .offprefix import panels

    ep = db.episodes
    dev, extra, n = panels(db)
    standard = Episodes(ep.lengths, ep.n, db.task)
    long_key = f"models/restricted/pusht_{ep.n}.json"
    check(
        sha(Path(long_key).read_bytes()) == inventory("clear-models")[long_key]["sha256"],
        "Long manifest",
    )
    long = np.array(read(long_key)["training"], dtype=int)
    short = np.array(spec("pusht")["training"], dtype=int)
    with Path("benchmarks/clear/trials.csv").open() as f:
        rows = [row for row in csv.DictReader(f) if row["task"] == "pusht"]
    out = dict(
        eligible=n,
        extra_development=describe(group, train, ep.ep[dev]),
        extra_reserved=describe(group, train, ep.ep[extra]),
        extra_against_training_and_development=describe(
            group, np.r_[train, ep.ep[dev], ep.ep[starts(db)]], ep.ep[extra]
        ),
        specialist_public=describe(group, standard.train, public(ep)),
        specialist_prospective=describe(group, standard.train, ep.ep[prospective(standard)]),
    )
    for level in ("strict", "moderate"):
        ids = [int(r["episode"]) for r in rows if r["level"] == level]
        check(len(ids) == 300, "CLEAR sample")
        for key, t in (("short", short), ("long", long)):
            out["clear_" + level + "_" + key] = describe(group, t, ids)
    return out


def public(ep):
    return ep.ep[np.concatenate([ep.public(n=100, seed=i) for i in EVAL])]


def audit(task):
    from fiber.data import Archive

    from .develop import starts
    from .partition import partition

    with Archive(task) as db:
        ep = db.episodes
        obs = np.column_stack([db._f[k][:][ep.offsets] for k in KEYS[task]])
        group, counts = families(obs)
        train, held = partition(task, ep)
        dev = ep.ep[starts(db)]
        out = dict(
            columns=KEYS[task],
            rows=len(obs),
            dimensions=obs.shape[1],
            initial_sha256=sha(obs.tobytes()),
            distinct=len(counts),
            min_size=int(counts.min()),
            max_size=int(counts.max()),
            runs=int(1 + np.count_nonzero(np.diff(group))),
            development=describe(group, train, dev),
            reserved=describe(group, train, held),
            public=describe(group, train, public(ep)),
            native=describe(group, train, ep.ep[ep.public(50, 42)]),
        )
        if task == "pusht":
            out["other"] = push_families(db, group, train)
    return out


def verify(report):
    check(list(report) == list(TASKS), "Task order")
    for task, item in report.items():
        check(item["columns"] == KEYS[task], "Initial observation")
        for key in ("development", "reserved", "public", "native"):
            result = item[key]
            check(result["draws_in_training"] == 0, "Training episode in evaluation")
            check(
                result["draws"] == dict(development=64, reserved=64, public=300, native=50)[key],
                "Size",
            )
    push = report["pusht"]
    check(
        push["runs"] == push["distinct"] == 185 and push["min_size"] == push["max_size"] == 101,
        "Unexpected PushT reset structure",
    )
    for key, row in push["other"].items():
        if key != "eligible":
            check(row["draws_in_training"] == 0, "Episode overlap")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    check(not (args.offline and args.write), "Need source archives")
    report = read(RESULT) if args.offline else {t: audit(t) for t in TASKS}
    verify(report)
    emit(RESULT, report, args.write)
    for t, item in report.items():
        print(t, item["distinct"], item["rows"], item["public"]["draws_with_training_reset"])
