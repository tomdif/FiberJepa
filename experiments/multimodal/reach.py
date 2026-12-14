"""Evaluate direct image-to-action prediction on new, disjoint whole episodes.

Generate and publish the starts before any policy sees the confirmation set.
The simulator alone receives goal coordinates. Controllers get RGB observations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint

from . import (
    audit,
    goal_plans,
    practice_run,
    robot_data,
    streams,
    tables,
    train,
)
from . import goal_run as gr
from .download import digest
from .robot_data import ensure

N = 256
SEED = 207114
TASKS = robot_data.DOMAINS
COHORTS = ("confirm", "joint")
REGISTRY = audit.PAPER / "goals" / "reach_starts.json"
OUT = audit.ROOT / "reach"
OPTIONS = ("direct", "slots", "cue", "swap", "constant", "cycle", "hold")
CONFIRM = {
    "practice_slots": ("direct", "cue", "swap", "constant", "cycle", "hold"),
    "practice_replay": ("direct", "slots"),
    "practice_cue": ("direct",),
    "practice_short": ("direct",),
    "unified_s0": ("direct",),
}


def sample(episode, task, blocked):
    """Two disjoint sets, uniform eligible episodes, then one uniform origin per episode."""
    mask = (episode.lengths > gr.OFFSET) & ~episode.ban
    mask[np.asarray(blocked, dtype=int)] = False
    pool = np.flatnonzero(mask)
    ensure(len(pool) >= N * len(COHORTS), "Too few new episodes")
    g = np.random.default_rng([SEED, TASKS.index(task)])
    ep = g.permutation(pool)[: N * len(COHORTS)]
    t = g.integers(0, episode.lengths[ep] - gr.OFFSET)
    return {
        name: (episode.offsets[chunk] + steps)
        for name, chunk, steps in zip(
            COHORTS, np.split(ep, len(COHORTS)), np.split(t, len(COHORTS)), strict=True
        )
    }


def register(db):
    task = db.task
    ep = db.episodes
    groups = robot_data.groups(ep, task)
    pack = audit.record(streams.DATA / task / "index.json")
    for split, ids in groups.items():
        ensure(ids.tolist() == pack[split]["episodes"], "Episode split changed")
    selection = sample(ep, task, np.concatenate(list(groups.values())))
    result = {}
    for name, row in selection.items():
        ensure(np.array_equal(ep.ep[row], ep.ep[row + gr.OFFSET]), "Crossed episode")
        result[name] = dict(
            row=row.tolist(),
            episode=ep.ep[row].tolist(),
            start=ep.st[row].tolist(),
            initial=hashlib.sha256(db.frames(row).tobytes()).hexdigest(),
            goal=hashlib.sha256(db.frames(row + gr.OFFSET).tobytes()).hexdigest(),
        )
    return result


class OtherGoal:
    """Change only the picture shown to the policy. Keep the simulator's true goal."""

    def __init__(self, db, rows):
        self.db = db
        self.task, self.act, self.episodes = db.task, db.act, db.episodes
        goals = np.asarray(rows) + gr.OFFSET
        ensure(len(goals) > 1 and len(np.unique(goals)) == len(goals), "Unpaired goals")
        self.other = dict(zip(goals, np.roll(goals, 1), strict=True))
        ensure(not self.other.keys() & set(rows), "Goal also used as start")

    def configure(self, *args):
        return self.db.configure(*args)

    def frames(self, rows):
        return self.db.frames([self.other.get(r, r) for r in rows])


def config(name, task, method, cohort, trained_slots):
    solvers = (goal_plans, gr, practice_run)
    return dict(
        weights=tables.identity(name),
        model=name,
        task=task,
        method=method,
        cohort=cohort,
        trained_slots=trained_slots,
        positions=digest(REGISTRY),
        episodes=N,
        commit=gr.STEP,
        offset=gr.OFFSET,
        seed=gr.BASE,
        budget=gr.BUDGET,
        source={m.__name__.split(".")[-1]: digest(Path(m.__file__)) for m in solvers},
        evaluator=digest(Path(__file__)),
    )


def policy(model, method, trained_slots):
    ensure(method in OPTIONS, "Unknown control")
    use = trained_slots if method not in ("slots", "cue") else method == "slots"
    cls = practice_run.PairedGoal if use else goal_plans.ImageGoal
    return cls(model, method if method in ("cycle", "constant", "hold") else "inverse")


def trial(db, rows, dest, controller, spec, verify):
    from fiber.evaluate import save_result

    if not dest.exists():
        ensure(not verify, "Missing logs")
        inputs = OtherGoal(db, rows) if spec["method"] == "swap" else db
        traces = gr.collect(controller, inputs, rows)
        save_result(dest, dict(config=spec, records=traces))
    record = audit.record(dest)
    ensure(record["config"] == spec and len(record["records"]) == N, "Changed protocol")
    gr.replay(db, rows, record["records"])
    hits = [r["first_hit"] for r in record["records"]]
    receipt = dict(sha256=digest(dest), success=sum(t > 0 for t in hits))
    proof = dest.with_suffix(".verified.json")
    if not verify and not proof.exists():
        save_result(proof, receipt)
    ensure(audit.record(proof) == receipt, "Replay receipt changed")
    print(db.task, spec["model"], spec["method"], receipt["success"], flush=True)


def run(a):
    import cv2

    from fiber.data import Archive

    cv2.setNumThreads(1)
    if a.register:
        ensure(not REGISTRY.exists(), "Never overwrite a registration")
        data = {}
        for task in TASKS:
            with Archive(task) as db:
                data[task] = register(db)
        REGISTRY.parent.mkdir(parents=True, exist_ok=True)
        with REGISTRY.open("x") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        print(digest(REGISTRY))
        return
    name = a.model.stem
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bundle = load_checkpoint(a.model, device=device, sha256=tables.identity(name))
    if a.cohort == "confirm":
        ensure(name in CONFIRM, "Unregistered model")
        methods = a.methods or CONFIRM[name]
        ensure(set(methods) <= set(CONFIRM[name]), "Unregistered control")
        trained = bool(practice_run.extra(name).get("slot_differences"))
    else:
        ensure(a.methods and a.query, "Declare the primary query and controls")
        methods, trained = a.methods, a.query == "slots"
    registry = audit.record(REGISTRY)
    for task in a.tasks:
        with Archive(task) as db:
            ensure(register(db) == registry[task], "Different episodes or observations")
            rows = np.array(registry[task][a.cohort]["row"])
            for method in methods:
                spec = config(name, task, method, a.cohort, trained)
                dest = OUT / a.cohort / name / f"{task}_{method}.json"
                trial(db, rows, dest, policy(bundle.model, method, trained), spec, a.verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--register", action="store_true")
    source.add_argument("--model", type=Path)
    p.add_argument("--cohort", choices=COHORTS, default="confirm")
    p.add_argument("--query", choices=("slots", "cue"))
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    p.add_argument("--methods", nargs="+", choices=OPTIONS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--verify", action="store_true")
    run(p.parse_args())
