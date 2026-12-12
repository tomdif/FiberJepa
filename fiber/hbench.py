"""Fixed H-JEPA task evaluator. Requires the authors' stable_worldmodel fork.

Only endpoints reach the policy. Native env initialization follows the
corresponding evaluation YAML, including Ant's settled, XY-neutral body pose.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from scripts.get_hjepa import FILES, download

from .evaluate import Observations, close_env, plan_observed, save_result

REPO = Path("research/H-JEPA")
BUDGET = {"pusht": 90, "cube": 30, "fourroom": 210, "ant": 350}
COMMIT = 10
LABEL = {"pusht": 75, "cube": 20, "fourroom": 75, "ant": None}


@dataclass(frozen=True)
class Feedback(Observations):
    # Leg/body proprioception, excluding global x and y, on Ant only.
    body: np.ndarray | None
    goal_body: np.ndarray | None
    elapsed_steps: int


def load_raw(task):
    p = download(task)  # also verifies each file hash
    if task == "ant":
        from sklearn.preprocessing import StandardScaler

        # The Ant file stores an unused scaler alongside the task tensors.
        allowed = [
            StandardScaler,
            np._core.multiarray._reconstruct,
            np._core.multiarray.scalar,
            np.ndarray,
            np.dtype,
        ]
        allowed += [
            type(np.dtype(t)) for t in ("float64", "int64", "float32", "int32", "U", "S", "bool")
        ]
        with torch.serialization.safe_globals(allowed):
            raw = torch.load(p, map_location="cpu", weights_only=True)
    else:
        raw = torch.load(p, map_location="cpu", weights_only=True)
    assert len(raw["data"]) == 50
    assert raw["goal_offset_steps"] == LABEL[task]
    return raw


def load_panel(task):
    raw = load_raw(task)
    out = []
    for i, ep in enumerate(raw["data"]):
        # Match the published release, which takes [0] and [-1].
        def endpoints(name):
            return np.stack([ep[name][0].numpy(), ep[name][-1].numpy()])

        if task == "ant":
            # Both observations are freshly rendered at the settled pose.
            pair = {"xy": endpoints("xy")}
        else:
            pair = {"pixels": endpoints("pixels").transpose(0, 2, 3, 1).copy()}
            keys = {
                "pusht": ["state"],
                "cube": ["qpos", "qvel", "privileged_block_0_pos", "privileged_block_0_quat"],
                "fourroom": ["state", "closed_door_idx", "distractor_xy"],
            }[task]
            pair.update({k: endpoints(k) for k in keys})
        pair.update(
            episode=int(raw["episodes_idx"][i]),
            start=int(raw["start_steps"][i]),
            length=len(ep["pixels"]),
        )
        out.append(pair)
    return out


def make(task):
    import gymnasium as gym
    import stable_worldmodel as swm

    if (REPO / "stable_worldmodel").resolve() != Path(swm.__file__).resolve().parent:
        raise RuntimeError("Use source scripts/hjepa_env.sh to select the H-JEPA fork.")
    cfg = yaml.safe_load((REPO / f"h_jepa/config/eval/{task}_flat.yaml").read_text())
    kw = cfg["world"].copy()
    assert cfg["eval"]["eval_budget"] == BUDGET[task]
    plan = cfg["plan_config"]
    assert plan["action_block"] * plan["receding_horizon"] == COMMIT
    for k in ("num_envs", "max_episode_steps", "frame_skip", "history_size"):
        kw.pop(k, None)
    env = gym.make(kw.pop("env_name"), render_mode="rgb_array", max_episode_steps=1000, **kw)
    if task == "ant":
        # AntMazeEnv is itself a Wrapper. Do not unwrap past it.
        while not hasattr(env, "settled_info_from_xy"):
            env = env.env
        return env
    return env.unwrapped


def body(info):
    # H-JEPA's data.keys_to_merge.proprio uses qpos[2:] and all qvel.
    out = np.r_[info["qpos"][2:], info["qvel"]].astype(np.float32)
    assert out.shape == (27,)
    return out


def setup(env, task, ex, seed):
    env.reset(seed=int(seed))
    if task == "ant":
        env.action_space.seed(int(seed))
        initial, goal = [env.settled_info_from_xy(xy, render_pixels=True) for xy in ex["xy"]]
        env.set_state(initial["qpos"], initial["qvel"])
        env.set_navigation_goal(goal_xy=goal["xy"])
        return initial["pixels"], goal["pixels"], body(initial), body(goal)
    if task in ("pusht", "fourroom"):
        if task == "fourroom":
            env._set_closed_door_idx(ex["closed_door_idx"][0])
        env._set_state(ex["state"][0])
        env._set_goal_state(ex["state"][1])
        if task == "fourroom":
            env._set_distractor_positions(ex["distractor_xy"][0])
    elif task == "cube":
        env.set_state(ex["qpos"][0], ex["qvel"][0])
        env.set_target_pos(0, ex["privileged_block_0_pos"][1], ex["privileged_block_0_quat"][1])
    return ex["pixels"][0], ex["pixels"][1], None, None


def batch_run(policy, task, cases, seed, index, budget, save=False):
    envs = []
    try:
        for _ in cases:
            envs.append(make(task))
        init = [setup(e, task, ex, seed + index + i) for i, (e, ex) in enumerate(zip(envs, cases))]
        pixels, goal, prop, gprop = [None if v[0] is None else np.stack(v) for v in zip(*init)]
        n = len(cases)
        na = envs[0].action_space.shape[-1]
        actions = np.zeros((n, budget, na), np.float32)
        hist = np.zeros((n, 5, na), np.float32)
        first = np.zeros(n, dtype=int)
        timing = []
        memory = [None] * n
        for j in range(0, budget, COMMIT):
            ids = np.flatnonzero(first == 0)
            if not len(ids):
                break
            obs = Feedback(
                pixels[ids],
                goal[ids],
                hist[ids],
                j > 0,
                None if prop is None else prop[ids],
                None if gprop is None else gprop[ids],
                j,
            )
            t = time.perf_counter()
            a = np.asarray(plan_observed(policy, obs, memory, ids), dtype=np.float32)
            timing.append((len(ids), time.perf_counter() - t))
            if (
                a.shape[0] != len(ids)
                or a.shape[1] < COMMIT
                or a.shape[2] != na
                or not np.isfinite(a).all()
            ):
                raise ValueError("bad actions")
            for u, i in enumerate(ids):
                block = a[u, :COMMIT]
                hist[i] = block[-5:]
                for s, action in enumerate(block):
                    actions[i, j + s] = action
                    ob, _, term, trunc, info = envs[i].step(action.astype(np.float64))
                    if term:
                        first[i] = j + s + 1
                        break
                    if trunc:
                        raise RuntimeError("unexpected truncation")
                if not first[i] and j + COMMIT < budget:
                    if task == "ant":
                        pixels[i] = ob
                        prop[i] = body(info)
                    else:
                        pixels[i] = envs[i].render()
        logs = []
        for ii, (case, hit) in enumerate(zip(cases, first)):
            row = dict(
                row=ii + index,
                episode=int(case["episode"]),
                start=int(case["start"]),
                frames=int(case["length"]),
                success=bool(hit),
                first_hit=int(hit),
                actions_sha256=hashlib.sha256(actions[ii].tobytes()).hexdigest(),
            )
            if save:
                row["actions"] = actions[ii, : hit or budget].tolist()
            logs.append(row)
        return logs, timing
    finally:
        for e in envs:
            close_env(e)


@torch.inference_mode()
def evaluate_h(policy, task, seed=42, batch=5, record=None, dev=None, save=False):
    t = time.monotonic()
    budget = BUDGET[task]
    panel = load_panel(task) if dev is None else dev
    rows = []
    times = []
    np.random.seed(seed)
    torch.manual_seed(seed)
    for i in range(0, len(panel), batch):
        rr, tt = batch_run(policy, task, panel[i : i + batch], seed, i, budget, save=save)
        rows.extend(rr)
        times.extend(tt)
        print(f"{len(rows)}/{len(panel)} solved {sum(x['success'] for x in rows)}", flush=True)
    first = np.array([r["first_hit"] for r in rows])
    elapsed = time.monotonic() - t
    out = dict(
        task=task,
        split="hjepa" if dev is None else "hdev",
        eval_seed=seed,
        task_file_sha256=FILES[task][1] if dev is None else None,
        offset=LABEL[task],
        budget=budget,
        commit=COMMIT,
        history=False,
        batch=batch,
        n=len(rows),
        policy=getattr(policy, "meta", {}),
        elapsed=elapsed,
        timings=times,
        success=100 * float((first > 0).mean()),
        successes=int((first > 0).sum()),
        first_plan=100 * float(((first > 0) & (first <= COMMIT)).mean()),
        policy_ms_per_plan=1000 * sum(r[1] for r in times) / sum(r[0] for r in times),
        mean_actions=float(np.where(first, first, budget).mean()),
        outcomes=rows,
    )
    if record:
        save_result(record, out)
    print(
        json.dumps({k: v for k, v in out.items() if k not in ("policy", "outcomes", "timings")}),
        flush=True,
    )
    return out
