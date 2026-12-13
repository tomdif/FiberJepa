"""Public regressions using one Unified policy. Keep familiar and fresh data separate."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .transcript import EVAL, FITS, ROOT, TASKS, check, emit, read
from .transfer import receipt, setup
from .transfer_lock import lock
from .transfer_methods import agent

OUT = ROOT / "unified-public"
LONG = ("cube", "pusht", "fourroom")
PACING = ("unified", "held_frame")


class HeldFrame:
    """Plan ten controls before acting. No simulator access between the two blocks."""

    step = 10

    def __init__(self, actor):
        check(actor.step == 5, "Block size")
        self.actor = actor
        self.meta = dict(actor.meta, commit=10, observations="hold current image for second block")

    def recurrent(self, obs, memory):
        first, state = self.actor.recurrent(obs, memory)
        block = first[:, :5].copy()
        retained = SimpleNamespace(current=obs.current, goal=obs.goal, history=block, replan=True)
        second, state = self.actor.recurrent(retained, state)
        return np.concatenate((block, second[:, :5]), axis=1), state


def item(actor, key, task, name, panel, offset, budget):
    return dict(
        panel=panel,
        task=task,
        offset=offset,
        seed=42,
        budget=budget,
        batch=10,
        commit=actor.step,
        history=False,
        variant=name,
        policy=actor.meta,
        lock=key,
    )


def fixed(seed, data):
    policy = agent("unified", seed)
    check(policy.meta == data["policies"][str(seed)]["unified"], "Controller identity")
    return policy


def long(task, seeds, arms, dest, verify):
    from fiber import hbench as h
    from fiber.evaluate import save_result, solve_batch

    from .horizon import BATCH, SEED, Images, pool, replay

    frozen, key = lock()
    db = Images(task)
    for seed in seeds:
        for name in arms:
            actor = fixed(seed, frozen)
            if name == "held_frame":
                actor = HeldFrame(actor)
            cfg = item(actor, key, task, name, h.FILES[task][1], db.offset, h.BUDGET[task])
            path = dest / "horizon" / task / f"{name}_{seed}.json"
            proof = path.with_suffix(".verified.json")
            if not path.exists():
                check(not verify and not proof.exists(), "Missing trace")
                records = []
                with pool(task) as envs:
                    for i in range(0, len(db.rows), BATCH):
                        rows, _ = solve_batch(
                            actor,
                            db,
                            db.rows[i : i + BATCH],
                            SEED + i,
                            d=db.offset,
                            budget=h.BUDGET[task],
                            commit=actor.step,
                            history=False,
                            save_actions=True,
                            pool=envs,
                        )
                        records.extend(rows)
                check(not path.exists(), "Collision")
                save_result(path, dict(config=cfg, records=records))
            saved = read(path)
            check(saved["config"] == cfg, "Changed config")
            replay(db, saved["records"])
            emit(proof, receipt(path, key, saved["records"]), not proof.exists() and not verify)
            f = np.asarray([r["first_hit"] for r in saved["records"]])
            print(task, seed, name, "replayed", len(f), "solved", int((f > 0).sum()), flush=True)


def short(task, seeds, dest, verify):
    from fiber.data import Archive

    from .confirm import pool, replay
    from .feedback import BATCH, HISTORY, simulate
    from .published import COHORTS
    from .standard import NO_HISTORY, without_history
    from .transcript import counts

    frozen, key = lock()
    with Archive(task) as db, pool(task, BATCH) as envs:
        for seed in seeds:
            policy = fixed(seed, frozen)
            out = dest / "familiar" / task / str(seed)
            for label, group in {**COHORTS, NO_HISTORY: EVAL}.items():
                for e in group:
                    path = out / f"{label}_{e}.json"
                    proof = path.with_suffix(".verified.json")
                    check(path.exists() or (not proof.exists() and not verify), "Missing trace")
                    if label == NO_HISTORY:
                        without_history(policy, db, envs, e, path)
                        rows = db.episodes.public(100, e, 25)
                    else:
                        simulate(policy, db, envs, e, label, path, False)
                        rows = db.episodes.sample(
                            HISTORY if label == HISTORY else "lewm",
                            n=100 if label == HISTORY else 50,
                            seed=e,
                        )
                    obj = read(path)
                    records = obj["records"]
                    replay(db, rows, records, e, BATCH, True)
                    check(counts([r["first_hit"] for r in records]) == obj["summary"], "Summary")
                    emit(proof, receipt(path, key, records), not proof.exists() and not verify)
                    print(task, seed, label, e, "replayed", len(records), flush=True)


@torch.inference_mode()
def run(panel, seeds, tasks, arms, dest, verify):
    setup()
    lock(verify_weights=True)
    if panel == "horizon":
        for task in tasks or LONG:
            check(task in LONG, "Long task")
            long(task, seeds, arms, dest, verify)
    else:
        for task in tasks or TASKS:
            check(task in TASKS, "Short task")
            short(task, seeds, dest, verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("familiar", "horizon"))
    p.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=FITS)
    p.add_argument("--tasks", nargs="+", choices=(*TASKS, "fourroom"))
    p.add_argument("--arms", nargs="+", choices=PACING, default=PACING)
    p.add_argument("--dest", type=Path, default=OUT)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
