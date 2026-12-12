"""OGBench native cube evaluation with JEPA4R's online RGB interface."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from jepa4r.policy.gciql.downstream import native_core as nc

NAMES = {1: "single", 2: "double", 3: "triple", 4: "quadruple"}
LIMIT = {1: 200, 2: 500, 3: 1000, 4: 600}
ROOT = Path("data/multi")


def play(count, validation=False):
    return ROOT / f"cube-{NAMES[count]}-play-v0{'-val' if validation else ''}.npz"


def camera(count):
    if count not in (2, 3):
        raise ValueError("camera calibrated for Cube Double and Triple")
    return dict(
        source_name="front",
        render_name="front_pixels",
        local_x_up_degrees=5.0,
        pullback_m=0.0,
        width=224,
        height=224,
        position=[1.287, 0.0, 0.509],
        fov=45.0,
        aa_samples=4,
    )


def make(count, seed=0):
    key = f"rgb{count}"
    nc.GROUPS[key] = dict(
        mode="rgb", cube_count=count, max_episode_steps=LIMIT[count], camera=camera(count)
    )
    env, cal = nc.make_env(key, seed)
    return env


def close(env):
    base = env.unwrapped
    if getattr(base, "_renderer", None) is not None:
        base._renderer.close()
        base._renderer = None
    env.close()


def seed_for(split, task, idx):
    if split == "paper":
        return nc.seed_for(task, idx)
    return {"dev": 170000000, "check": 870000000, "study": 270000000}[split] + task * 100000 + idx


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    goal: np.ndarray
    arm: np.ndarray | None
    targets: np.ndarray | None


def trial(policy, env, seed, task, count, blind=False, limit=None, keep=False, debug=None):
    np.random.seed(seed)
    random.seed(seed)
    ob, info = env.reset(seed=seed, options={"task_id": task, "render_goal": True})
    target = None if blind else nc.goal_xyz(info["goal"].astype(np.float32)).reshape(count, 3)
    goal = info["goal_rendered"].copy()
    policy.reset()
    acts = []
    success = False
    for i in range(limit or LIMIT[count]):
        arm = None if blind else ob[:19].astype(np.float32)
        frame = Frame(env.unwrapped.render(camera="front_pixels"), goal, arm, target)
        a = np.asarray(policy(frame), np.float32)
        if a.shape != (5,) or not np.isfinite(a).all():
            raise ValueError("invalid action")
        a = np.clip(a, -1, 1)
        acts.append(a)
        if debug is not None:
            debug(i, frame, ob.copy(), a.copy(), policy)
        ob, reward, terminated, truncated, info = env.step(a)
        if terminated or truncated:
            success = bool(info["success"])
            break
    row = dict(
        task_id=task,
        seed=seed,
        actions_sha256=hashlib.sha256(np.stack(acts).tobytes()).hexdigest(),
        success=success,
        steps=len(acts),
        first_hit=len(acts) if success else 0,
    )
    if keep:
        row["actions"] = np.stack(acts).tolist()
    return row
