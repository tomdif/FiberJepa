"""Run one action-selection rule on every source and replay commands from fresh resets."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint

from . import audit, goal_plans, robot_data, streams, train
from .download import digest
from .robot_data import ensure

BUDGET = 50
STEP = 4
OFFSET = 25
BATCH = 8
BASE = 920103
DEST = audit.ROOT / "goals"


def pick(lengths, episodes, split):
    ensure(split in ("dev", "test"), "Unknown split")
    use = np.asarray(episodes)
    ensure(len(use) == len(set(use.tolist())) == 64, "One start per episode")
    n = lengths[use] - OFFSET
    ensure((n > 0).all(), "Short trajectory")
    rng = np.random.default_rng([BASE, 0 if split == "dev" else 1])
    return rng.integers(0, n)


def rows(db, split):
    group = audit.record(streams.DATA / db.task / "index.json")[split]["episodes"]
    ensure(robot_data.groups(db.episodes, db.task)[split].tolist() == group, "Different episodes")
    steps = pick(db.episodes.lengths, group, split)
    return db.episodes.offsets[group] + steps


def actions(record, axes):
    t = record["first_hit"]
    ensure(type(t) is int and 0 <= t <= BUDGET and record["success"] is bool(t), "Hit time")
    raw = np.asarray(record["actions"], dtype="<f4")
    ensure(
        raw.shape == (t or BUDGET, axes)
        and np.isfinite(raw).all()
        and np.max(np.abs(raw)) <= 1
        and np.array_equal(raw, record["actions"]),
        "Action shape or range",
    )
    padded = np.pad(raw, ((0, BUDGET - len(raw)), (0, 0)))
    ensure(
        hashlib.sha256(padded.tobytes()).hexdigest() == record["actions_sha256"], "Changed actions"
    )
    return raw


def replay(db, indices, records):
    from fiber.evaluate import close_env, make_env

    env = make_env(db.task)
    try:
        for i, (r, j) in enumerate(zip(records, indices, strict=True)):
            ensure(
                r["row"] == j
                and r["episode"] == db.episodes.ep[j]
                and r["start"] == db.episodes.st[j],
                "Changed start",
            )
            db.configure(env, int(j), OFFSET, BASE + i)
            first = 0
            for t, u in enumerate(actions(r, db.act.shape[1]), 1):
                _, _, done, stop, _ = env.step(u.astype(np.float64))
                ensure(not stop, "Truncated")
                if done:
                    first = t
                    break
            ensure(first == r["first_hit"], "Different first-hit time")
    finally:
        close_env(env)


def collect(policy, db, indices):
    from fiber.evaluate import close_env, make_env, solve_batch

    records = []
    active = []
    try:
        for _ in range(min(BATCH, len(indices))):
            active.append(make_env(db.task))
        for i in range(0, len(indices), BATCH):
            row, _ = solve_batch(
                policy,
                db,
                indices[i : i + BATCH],
                BASE + i,
                d=OFFSET,
                budget=BUDGET,
                commit=STEP,
                history=False,
                save_actions=True,
                pool=active,
            )
            records.extend(row)
    finally:
        for e in active:
            close_env(e)
    return records


def meta(bundle, name, task, method, split, n):
    return dict(
        weights=bundle.info["sha256"],
        name=name,
        task=task,
        method=method,
        split=split,
        source=audit.pack_hash(task, split),
        observations="current_and_goal_rgb",
        episodes=n,
        step=STEP,
        offset=OFFSET,
        budget=BUDGET,
        seed=BASE,
        solver=digest(Path(goal_plans.__file__)),
        run=digest(Path(__file__)),
    )


def run(a):
    import cv2

    from fiber.data import Archive
    from fiber.evaluate import save_result

    cv2.setNumThreads(1)
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bundle = load_checkpoint(a.model, device=device, sha256=a.sha256)
    name = a.model.stem
    ensure(0 < a.n <= 64 and (a.split == "dev" or a.n == 64), "Use all sixty-four final episodes")
    for task in a.tasks:
        with Archive(task) as db:
            indices = rows(db, a.split)[: a.n]
            for method in a.methods:
                spec = meta(bundle, name, task, method, a.split, a.n)
                target = a.out / name / a.split / (task + "_" + method + ".json")
                if not target.exists():
                    ensure(not a.verify, "Missing episode file")
                    policy = goal_plans.ImageGoal(bundle.model, method)
                    records = collect(policy, db, indices)
                    save_result(target, dict(config=spec, records=records))
                log = audit.record(target)
                ensure(log["config"] == spec, "Different recipe")
                replay(db, indices, log["records"])
                times = [r["first_hit"] for r in log["records"]]
                receipt = dict(
                    sha256=digest(target),
                    hits={str(t): sum(0 < x <= t for x in times) for t in (8, 15, 25, 50)},
                )
                proof = target.with_suffix(".verified.json")
                if not proof.exists() and not a.verify:
                    save_result(proof, receipt)
                ensure(receipt == audit.record(proof), "Changed proof")
                print(task, name, a.split, method, len(times), receipt["hits"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--tasks", nargs="+", choices=robot_data.DOMAINS, default=robot_data.DOMAINS)
    p.add_argument("--methods", nargs="+", choices=goal_plans.METHODS, default=goal_plans.METHODS)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--verify", action="store_true")
    run(p.parse_args())
