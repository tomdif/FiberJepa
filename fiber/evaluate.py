"""LeWM start/goal scoring with a narrow image-and-history policy interface."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .data import EVAL_SEEDS, Archive

ENV = dict(
    pusht=("swm/PushT-v1", {}),
    tworoom=("swm/TwoRoom-v1", {}),
    reacher=("swm/ReacherDMControl-v0", dict(task="qpos_match")),
    cube=(
        "swm/OGBCube-v0",
        dict(
            env_type="single",
            ob_type="states",
            multiview=False,
            height=224,
            width=224,
            visualize_info=False,
            terminate_at_goal=True,
        ),
    ),
)


def make_env(task):
    import gymnasium as gym
    import stable_worldmodel  # noqa

    name, kw = ENV[task]
    return gym.make(name, render_mode="rgb_array", max_episode_steps=1000, **kw).unwrapped


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save_result(filename, obj):
    path = Path(filename)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


@dataclass(frozen=True)
class Observations:
    current: np.ndarray
    goal: np.ndarray
    history: np.ndarray
    # For diagnostics of initial conditions, not dataset time.
    replan: bool


def plan_observed(policy, obs, memory, idx):
    """Carry only policy-produced beliefs for the next call on the same stream.

    The evaluator handles stream assignment. The network never receives a
    dataset row, a success bit, or an environment handle.
    """
    if not hasattr(policy, "recurrent"):
        return policy(obs)
    plan, state = policy.recurrent(obs, [memory[i] for i in idx])
    if len(state) != len(idx):
        raise ValueError("state must be batched in the order of inputs")
    for i, value in zip(idx, state):
        memory[i] = value
    return plan


def close_env(e):
    if getattr(e, "_renderer", None) is not None:
        e._renderer.close()
        e._renderer = None
    e.close()


def solve_batch(
    policy, db, rows, seed, d=25, budget=50, commit=25, history=True, save_actions=False, pool=None
):
    """One independent rollout for each requested start. No branching or resets after success."""
    n = len(rows)
    envs = [make_env(db.task) for _ in range(n)] if pool is None else pool[:n]
    try:
        for j, e in enumerate(envs):
            db.configure(e, int(rows[j]), d, seed + j)
        goals = db.frames(rows + d)
        current = db.frames(rows)
        na = db.act.shape[1]
        hist = db.histories(rows) if history else np.zeros((n, 5, na), np.float32)
        acts = np.zeros((n, budget, na), np.float32)
        first = np.zeros(n, dtype=np.int32)
        times = []
        memory = [None] * n
        for start in range(0, budget, commit):
            idx = np.flatnonzero(first == 0)
            if not len(idx):
                break
            if start:
                current = np.stack([envs[i].render() for i in idx])
            inp = Observations(current.copy(), goals[idx].copy(), hist[idx].copy(), bool(start))
            t = time.perf_counter()
            plan = np.asarray(plan_observed(policy, inp, memory, idx), dtype=np.float32)
            times.append((len(idx), time.perf_counter() - t))
            length = min(commit, budget - start)
            if (
                plan.shape[0] != len(idx)
                or plan.shape[1] < length
                or plan.shape[2] != na
                or not np.isfinite(plan).all()
            ):
                raise ValueError(f"bad action plan {plan.shape} or nonfinite")
            for local, i in enumerate(idx):
                block = plan[local, :length]
                hist[i] = np.concatenate([hist[i], block], 0)[-5:]
                for k, a in enumerate(block):
                    acts[i, start + k] = a
                    _, _, term, trunc, _ = envs[i].step(a.astype(np.float64))
                    if term:
                        first[i] = start + k + 1
                        break
                    if trunc:
                        raise RuntimeError("unexpected truncation")
        ep = db.episodes
        logs = []
        for j, r in enumerate(rows):
            row = dict(
                row=int(r),
                episode=int(ep.ep[r]),
                start=int(ep.st[r]),
                success=bool(first[j]),
                first_hit=int(first[j]),
                actions_sha256=hashlib.sha256(acts[j].tobytes()).hexdigest(),
            )
            if save_actions:
                row["actions"] = acts[j, : first[j] or budget].tolist()
            logs.append(row)
        return logs, times
    finally:
        if pool is None:
            for e in envs:
                close_env(e)


@torch.inference_mode()
def evaluate(
    policy,
    task,
    split="val",
    n=None,
    seed=42,
    d=25,
    budget=50,
    commit=25,
    history=True,
    batch=50,
    root="data",
    record=None,
    save_actions=False,
    reuse=None,
):
    if split == "official" and (seed not in EVAL_SEEDS or n not in (None, 100)):
        raise ValueError("official panel uses 100 starts for each seed 0, 1, 42")
    if reuse is None:
        reuse = task == "reacher"
    t = time.monotonic()
    with Archive(task, root) as db:
        if split == "contact_study":
            from .push_panels import contact_study

            assert task == "pusht"
            rows = contact_study(db, d, n)
        elif split == "prospective":
            from .push_panels import prospective

            assert task == "pusht" and n is None
            rows = prospective(db.episodes, d)
        elif split == "occluded_study":
            from .border_search import diagnostic_rows

            assert task == "pusht"
            rows = diagnostic_rows(db, d, n)
        else:
            rows = db.episodes.sample(split, n, seed, d)
        logs, times = [], []
        # MuJoCo construction compiles an entire XML model. Pool only
        # unwrapped instances. Each episode still gets a native reset and
        # a fresh initial state, target, observation, and action history.
        pool = None
        if reuse and task in ("reacher", "cube"):
            pool = [make_env(task) for _ in range(min(batch, len(rows)))]
        try:
            for j in range(0, len(rows), batch):
                sub = rows[j : j + batch]
                part, timing = solve_batch(
                    policy, db, sub, seed + j, d, budget, commit, history, save_actions, pool=pool
                )
                logs.extend(part)
                times.extend(timing)
        finally:
            for env in pool or []:
                close_env(env)
    first = np.array([x["first_hit"] for x in logs])
    out = dict(
        task=task,
        split=split,
        n=len(rows),
        eval_seed=seed,
        offset=d,
        budget=budget,
        commit=commit,
        history=history,
        batch=batch,
        reuse=reuse,
        elapsed=time.monotonic() - t,
        success=100 * float((first > 0).mean()),
        first_plan=100 * float(((first > 0) & (first <= commit)).mean()),
        successes=int((first > 0).sum()),
        mean_actions=float(np.where(first, first, budget).mean()),
        policy_ms_per_plan=1000 * sum(x[1] for x in times) / sum(x[0] for x in times),
        policy=getattr(policy, "meta", {}),
        timings=times,
        outcomes=logs,
    )
    if record:
        save_result(record, out)
    print(
        json.dumps(
            {
                k: out[k]
                for k in (
                    "task",
                    "split",
                    "n",
                    "eval_seed",
                    "success",
                    "first_plan",
                    "successes",
                    "mean_actions",
                    "policy_ms_per_plan",
                    "elapsed",
                )
            }
        ),
        flush=True,
    )
    return out
