"""Independent comparison using paired resets in the native environment.

Only render on observation stages. A guard raises if a controller attempts
to read a camera frame at any other point. Reset observations and goal hashes
are for pairing only, inaccessible to the policies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import gymnasium as gym
import numpy as np
import torch

from fiber.evaluate import save_result, sha
from fiber.multi.bench import Frame, close, nc, seed_for
from fiber.multi.large import make
from fiber.multi.responses import METHODS, Comparison

ROOT = Path("results/paired")
LIMIT = 1500


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def trial(policy, s, task, idx):
    np.random.seed(s)
    random.seed(s)
    rng = np.random.default_rng([89133, s])
    sample = gym.spaces.Box.sample

    def seeded(box, *args, **kw):
        box.seed(int(rng.integers(2**31)))
        return sample(box, *args, **kw)

    with patch.object(gym.spaces.Box, "sample", seeded):
        world = make(8, s)
    try:
        with patch.object(gym.spaces.Box, "sample", seeded):
            ob, info = world.reset(seed=s, options={"task_id": task, "render_goal": True})
        goal = info["goal_rendered"].copy()
        target = nc.goal_xyz(info["goal"].astype(np.float32)).reshape(8, 3)
        initial = digest(ob)
        goal_hash = digest(target)
        policy.reset()
        acts = []
        times = [[], []]
        success = False
        for i in range(LIMIT):
            scan = policy.stage == "observe"
            image = world.unwrapped.render(camera="front_pixels") if scan else None
            arm = ob[:19].astype(np.float32)
            frame = Frame(image, goal, arm, target)
            k = policy.scans
            t = time.perf_counter_ns()
            act = policy(frame)
            full = policy.scans > k
            times[int(full)].append(time.perf_counter_ns() - t)
            assert not full or image is not None
            action = np.asarray(act, np.float32).clip(-1, 1)
            assert action.shape == (5,) and np.isfinite(action).all()
            acts.append(action)
            ob, _, term, trunc, info = world.step(action)
            if term or trunc:
                success = bool(info["success"])
                break
        a = np.stack(acts)
        return dict(
            seed=s,
            task_id=task,
            index=idx,
            initial=initial,
            goal=goal_hash,
            success=success,
            first_hit=len(a) if success else 0,
            steps=len(a),
            grasp_misses=policy.grasp_misses,
            scans=policy.scans,
            moves=policy.log,
            actions=a.tolist(),
            actions_sha=digest(a),
            call_ns=times,
        )
    finally:
        close(world)


def run(method, seed, split, episodes, offset):
    if split == "check":
        assert episodes == 50 and offset == 0
    out = ROOT / split
    out.mkdir(exist_ok=True, parents=True)
    destination = out / f"{method}_{seed}.json"
    journal = destination.with_suffix(".jsonl")
    p = Comparison(seed, method)
    source = {
        name: sha(f"fiber/multi/{name}.py")
        for name in [
            "bench",
            "responses",
            "large",
            "scene",
            "evidence",
            "clearance",
            "vision",
            "policy",
            "memory",
            "grip",
        ]
    }
    meta = dict(
        split=split,
        episodes=episodes,
        offset=offset,
        method=method,
        seed=seed,
        policy=p.meta,
        sources=source,
        evaluator=sha(__file__),
        budget=LIMIT,
    )
    if journal.exists():
        raw = [json.loads(line) for line in journal.read_text().splitlines()]
        assert meta == raw[0]
        rows = raw[1:]
    else:
        journal.write_text(json.dumps(meta) + "\n")
        rows = []
    written = {r["seed"] for r in rows}
    t = time.monotonic()
    for task in range(1, 6):
        for idx in range(offset, offset + episodes):
            s = seed_for(split, task, idx)
            if s in written:
                continue
            result = trial(p, s, task, idx)
            with journal.open("a") as f:
                f.write(json.dumps(result, allow_nan=False) + "\n")
            rows.append(result)
            if len(rows) % 10 == 0 or not result["success"] or idx == offset + episodes - 1:
                print(
                    method,
                    seed,
                    task,
                    len(rows),
                    "hit",
                    sum(x["success"] for x in rows),
                    "mean steps",
                    round(np.mean([x["steps"] for x in rows]), 2),
                    "misses",
                    sum(x["grasp_misses"] for x in rows),
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
    assert len(rows) == episodes * 5
    save_result(destination, dict(**meta, outcomes=rows))


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("--method", nargs="+", choices=METHODS, required=True)
    q.add_argument("--seed", type=int, required=True)
    q.add_argument("--split", choices=["dev", "check"], default="dev")
    q.add_argument("--episodes", type=int, default=5)
    q.add_argument("--offset", type=int, default=0)
    o = q.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    for m in o.method:
        run(m, o.seed, o.split, o.episodes, o.offset)
