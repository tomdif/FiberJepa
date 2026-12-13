"""Evaluate and independently replay the fixed four-task confirmation panels.

Only completion counts are logged. Each output uses its own ordered simulator
pool. A preexisting file must pass physical replay before it can be reused.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from fiber.data import Archive
from fiber.evaluate import close_env, make_env, save_result, solve_batch

from .challenge import (
    ALL,
    BATCH,
    COMMANDS,
    FITS,
    INTERNAL,
    OUT,
    SOURCE,
    arms,
    digest,
    draws,
    filename,
    lock,
    make,
    raw_config,
)
from .develop import starts
from .practice import Scenes, initialize
from .sampling import EVALUATION, frames
from .transcript import check, check_trial, counts, emit, read, sha


@contextmanager
def pool(task, n):
    envs = []
    try:
        for _ in range(n):
            envs.append(make_env(task))
        yield envs
    finally:
        for env in envs:
            close_env(env)


class Cached:
    """Cache only the two input frames after verifying all pairs for the panel."""

    def __init__(self, db, table):
        self.task = db.task
        self.episodes = db.episodes
        self.act = db.act
        self.configure = db.configure
        self.rows = np.array([r["row"] for r in table])
        for k, ref in (("episode", db.episodes.ep), ("start", db.episodes.st)):
            check(np.array_equal(ref[self.rows], [r[k] for r in table]), "Changed start")
        ids = np.r_[self.rows, self.rows + 25]
        check(len(np.unique(ids)) == len(ids), "Input overlap")
        self.index = {r: i for i, r in enumerate(ids)}
        self.pixels = np.empty((len(ids), 224, 224, 3), np.uint8)
        for i in range(0, len(ids), 64):
            v = db.frames(ids[i : i + 64])
            check(v.dtype == np.uint8 and v.shape[1:] == (224, 224, 3), "RGB")
            self.pixels[i : i + len(v)] = v
        for offset, key in ((0, "current"), (25, "goal")):
            check(
                list(frames(self, self.rows + offset)) == [r[key] for r in table], "Frame mismatch"
            )
        self.pixels.flags.writeable = False

    def frames(self, ids):
        return self.pixels[[self.index[r] for r in ids]]


@contextmanager
def scene(panel, table):
    if panel == "generated":
        yield Cached(Scenes("new"), table)
    else:
        with Archive(SOURCE[panel]) as db:
            yield Cached(db, table)


def collect(agent, db, rows, seed, batch):
    check(agent.step == COMMANDS, "Feedback")
    records = []
    with pool(db.task, min(batch, len(rows))) as envs:
        for i in range(0, len(rows), batch):
            section, _ = solve_batch(
                agent,
                db,
                rows[i : i + batch],
                seed + i,
                commit=COMMANDS,
                history=False,
                save_actions=True,
                pool=envs,
            )
            records.extend(section)
    return records


def replay(db, rows, records, seed, batch, bound):
    """Start fresh simulators and execute the recorded requests, without a policy."""
    check(len(rows) == len(records), "Record count")
    with pool(db.task, min(batch, len(rows))) as envs:
        for i, (row, item) in enumerate(zip(rows, records, strict=True)):
            r, e, t, hit = check_trial(item, db.task, bound=bound)
            check((r, e, t) == (row, db.episodes.ep[row], db.episodes.st[row]), "Order")
            env = envs[i % batch]
            db.configure(env, int(row), 25, seed + i)
            first = 0
            for j, u in enumerate(np.asarray(item["actions"], dtype="<f4"), 1):
                _, _, done, truncated, _ = env.step(u.astype(np.float64))
                check(not truncated, "Truncation")
                if done:
                    first = j
                    break
            check(first == hit, f"Replay mismatch at index {i}")


def verify(path, db, cfg):
    obj = read(path)
    check(obj["config"] == cfg, "Unmatched record")
    rec = obj["records"]
    check(counts([x["first_hit"] for x in rec]) == obj["summary"], "Incorrect summary")
    replay(db, db.rows, rec, EVALUATION, BATCH, cfg["variant"] != "e5")
    return dict(
        records=len(rec),
        file=digest(path),
        lock=cfg["lock"],
        commands=sha(b"".join(bytes.fromhex(x["actions_sha256"]) for x in rec)),
    )


@torch.inference_mode()
def run(mode, panels, seeds, rules, dest):
    data, key = lock(weights=mode == "run")
    initialize()
    if mode == "run" and "e5" in rules:
        check(
            list(rules) == ["e5"] and list(panels) == ["generated"],
            "Run the E5 reference in a separate process",
        )
    ids = draws()
    for panel in panels:
        check(set(rules).issubset(arms(panel)), "Reference unavailable on archive")
        with scene(panel, ids[panel]) as db:
            for seed in seeds:
                for rule in rules:
                    cfg = raw_config(data, key, panel, seed, rule)
                    path = dest / filename(panel, seed, rule)
                    receipt = path.with_suffix(".verified.json")
                    if not path.exists():
                        check(mode == "run" and not receipt.exists(), "Missing raw data")
                        a = make(rule, seed, device="cuda")
                        check(a.meta == cfg["policy"], "Unexpected policy")
                        rec = collect(a, db, db.rows, EVALUATION, BATCH)
                        del a
                        stats = counts([r["first_hit"] for r in rec])
                        check(not path.exists(), "Output collision")
                        save_result(path, dict(config=cfg, records=rec, summary=stats))
                    proof = verify(path, db, cfg)
                    emit(receipt, proof, write=not receipt.exists() and mode == "run")
                    check(lock()[1] == key, "Registration changed")
                    print(panel, seed, rule, "replayed", len(db.rows), flush=True)


@torch.inference_mode()
def smoke(rules, seeds, panels):
    """Exercise the harness on practice cases only. Save no results."""
    initialize()
    from contextlib import nullcontext

    if "e5" in rules:
        check(list(rules) == ["e5"] and list(panels) == ["generated"], "Isolate E5")
    for panel in panels:
        scene = nullcontext(Scenes("practice")) if panel == "generated" else Archive(SOURCE[panel])
        with scene as db:
            rows = db.rows[:18] if panel == "generated" else starts(db)[:18]
            for rule in rules:
                for seed in seeds:
                    a = make(rule, seed, device="cuda")
                    records = collect(a, db, rows, EVALUATION, BATCH)
                    replay(db, rows, records, EVALUATION, BATCH, rule != "e5")
                    print("Practice", panel, seed, rule, "replayed", len(rows), flush=True)
                    del a


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "run", "replay"))
    parser.add_argument("--seeds", type=int, choices=FITS, nargs="+", default=FITS)
    parser.add_argument("--panels", choices=list(SOURCE), nargs="+", default=list(SOURCE))
    parser.add_argument("--rules", choices=ALL, nargs="+", default=INTERNAL)
    parser.add_argument("--dest", type=Path, default=OUT)
    args = parser.parse_args()
    if args.mode == "smoke":
        smoke(args.rules, args.seeds, args.panels)
    else:
        run(**vars(args))
