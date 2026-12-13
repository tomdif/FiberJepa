"""A development and a disjoint confirmation panel of difficult elbow targets.

The difficulty condition is diagnostic. The policy does not receive it.
We keep an unscreened sample separately to measure ordinary performance.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fiber.data import Archive
from fiber.evaluate import close_env, make_env, save_result, solve_batch

from .data import check
from .develop import spec, summarize
from .extra import policy
from .practice import initialize
from .transcript import ROOT, read

DEST = ROOT / "strain"
SEED = 35098153
DEV = 128
TEST = 512
LIMIT = 2.845
BATCH = 16


def source(db):
    ep = db.episodes
    eligible = (ep.offsets >= ep.prefix) & ~ep.ban & (ep.lengths >= 31)
    for cat in ("test", "val", "train", "reserve", "study", "extra", "audit"):
        eligible[getattr(ep, cat)] = False
    eligible[spec(db.task)["excluded_ids"]] = False
    for d in (25, 50, 75):
        for n in (50, 100, 500):
            for seed in (0, 1, 42):
                eligible[ep.ep[ep.public(n, seed, d)]] = False
    return eligible


def selection(ep, eligible, angle):
    n = DEV + TEST
    rng = np.random.default_rng(SEED)
    ordinary = rng.permutation(np.flatnonzero(eligible))[:n]
    usual = ep.offsets[ordinary] + rng.integers(0, ep.lengths[ordinary] - 25)
    remaining = eligible.copy()
    remaining[ordinary] = False
    pool = np.flatnonzero(remaining[ep.ep] & (ep.st >= 25) & (np.abs(angle) > LIMIT))
    options, first, count = np.unique(ep.ep[pool], return_index=True, return_counts=True)
    check(len(options) >= n, "Insufficient disjoint sources")
    ids = rng.permutation(len(options))[:n]
    hard = pool[first[ids] + rng.integers(0, count[ids])] - 25
    both = np.r_[usual, hard]
    check(
        np.array_equal(ep.ep[both], ep.ep[both + 25]) and len(np.unique(ep.ep[both])) == 2 * n,
        "Panel overlap",
    )
    check(
        eligible[ep.ep[both]].all() and (np.abs(angle[hard + 25]) > LIMIT).all(), "Elbow definition"
    )
    return np.r_[usual[:DEV], hard[:DEV]], np.r_[usual[DEV:], hard[DEV:]]


def panels(db):
    check(db.task == "reacher", "Unexpected environment")
    return selection(db.episodes, source(db), db._f["qpos"][:, 1])


@torch.inference_mode()
def run(model, settings, device):
    initialize()
    agents = {s: policy(model, device, s) for s in settings}
    envs = []
    try:
        with Archive("reacher") as db:
            rows, _ = panels(db)
            for _ in range(BATCH):
                envs.append(make_env(db.task))
            for s, agent in agents.items():
                path = DEST / model.stem / (s + ".json")
                config = dict(
                    task=db.task,
                    variant=s,
                    policy=agent.meta,
                    history=False,
                    n=len(rows),
                    budget=50,
                    offset=25,
                    seed=SEED,
                    batch=BATCH,
                    split=DEV,
                    smoke=False,
                )
                if path.exists():
                    old = read(path)
                    check(
                        old["config"] == config
                        and [r["row"] for r in old["records"]] == list(rows),
                        "Stale results",
                    )
                    continue
                trial = []
                for i in range(0, len(rows), BATCH):
                    rec, _ = solve_batch(
                        agent,
                        db,
                        rows[i : i + BATCH],
                        SEED + i,
                        commit=5,
                        save_actions=True,
                        history=False,
                        pool=envs,
                    )
                    trial.extend(rec)
                save_result(path, dict(config=config, records=trial, summary=summarize(trial)))
                f = np.array([r["first_hit"] for r in trial]).reshape(2, -1)
                print(
                    model.stem,
                    s,
                    (f > 0).sum(1).tolist(),
                    ((f > 0) & (f <= 25)).sum(1).tolist(),
                    flush=True,
                )
    finally:
        for e in envs:
            close_env(e)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("settings", nargs="+")
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
