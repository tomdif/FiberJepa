"""Direct replication using the H-JEPA repository's World.evaluate_from_dataset."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import stable_worldmodel as swm
import torch
import yaml

from fiber.data import SEEDS
from fiber.evaluate import plan_observed, save_result
from fiber.hbench import BUDGET, COMMIT, FILES, LABEL, REPO, Feedback, load_raw
from scripts.run_hjepa import build_policy


class Adapter:
    def __init__(self, policy, task, world):
        self.policy = policy
        self.task = task
        self.world = world

    def set_env(self, env):
        self.count = env.num_envs
        self.na = env.single_action_space.shape[-1]

    def reset(self):
        n = self.count
        self.history = np.zeros((n, 5, self.na), np.float32)
        self.memory = [None] * n
        self.done = np.zeros(n, bool)
        self.acts = np.zeros((n, BUDGET[self.task], self.na), np.float32)
        self.i = 0

    @torch.inference_mode()
    def get_action(self, info, **kwargs):
        if self.i:
            self.done |= self.world.terminateds
        if self.i % COMMIT == 0:
            ids = np.flatnonzero(~self.done)
            if len(ids):

                def obs(key):
                    return info[key][ids, -1].copy()

                def body(prefix):
                    if self.task != "ant":
                        return None
                    x = np.concatenate([obs(prefix + "qpos")[:, 2:], obs(prefix + "qvel")], axis=1)
                    assert x.shape == (len(ids), 27)
                    return x.astype(np.float32)

                fb = Feedback(
                    obs("pixels"),
                    obs("goal"),
                    self.history[ids].copy(),
                    bool(self.i),
                    body(""),
                    body("goal_"),
                    self.i,
                )
                plan = np.asarray(
                    plan_observed(self.policy, fb, self.memory, ids), dtype=np.float32
                )
                assert plan.shape[1] >= COMMIT and np.isfinite(plan).all()
                self.acts[ids, self.i : self.i + COMMIT] = plan[:, :COMMIT]
                self.history[ids] = plan[:, COMMIT - 5 : COMMIT]
        self.acts[self.done, self.i] = 0
        self.i += 1
        return self.acts[:, self.i - 1].copy()


@torch.no_grad()
def run(task, seed, batch, device, tag, limit=None):
    assert (REPO / "stable_worldmodel").resolve() == Path(swm.__file__).resolve().parent
    raw = load_raw(task)
    n = limit or len(raw["data"])
    cfg = yaml.safe_load((REPO / f"h_jepa/config/eval/{task}_flat.yaml").read_text())
    ev = cfg["eval"]
    assert BUDGET[task] == ev["eval_budget"]
    np.random.seed(seed)
    torch.manual_seed(seed)
    policy = build_policy(task, seed, device)
    logs = []
    t = time.monotonic()
    for start in range(0, n, batch):
        end = min(n, start + batch)
        chunk = {
            **raw,
            "data": [dict(x) for x in raw["data"][start:end]],
            "episodes_idx": raw["episodes_idx"][start:end],
        }
        kw = {**cfg["world"], "num_envs": end - start, "max_episode_steps": 2 * ev["eval_budget"]}
        world = swm.World(**kw, image_shape=(ev["img_size"],) * 2)
        try:
            base = Adapter(policy, task, world)
            world.set_policy(base)
            result = world.evaluate_from_dataset(
                None,
                episodes_idx=None,
                start_steps=None,
                goal_offset_steps=ev["goal_offset_steps"],
                eval_budget=ev["eval_budget"],
                callables=ev["callables"],
                load_eval_trajs_path=chunk,
                start_state_mode=ev.get("start_state_mode", "dataset_full"),
                goal_state_mode=ev.get("goal_state_mode", "dataset_full"),
            )
            ok = result["episode_successes"]
            first = np.nan_to_num(result["steps_to_success"]).astype(int)
            assert np.array_equal(ok, first > 0)
            for i, hit in enumerate(first):
                k = i + start
                logs.append(
                    dict(
                        row=k,
                        episode=int(raw["episodes_idx"][k]),
                        start=int(raw["start_steps"][k]),
                        success=bool(ok[i]),
                        first_hit=int(hit),
                        actions_sha256=hashlib.sha256(base.acts[i].tobytes()).hexdigest(),
                        actions=base.acts[i, : hit or BUDGET[task]].tolist(),
                    )
                )
            print(
                task,
                seed,
                end,
                sum(x["success"] for x in logs),
                round(time.monotonic() - t, 2),
                flush=True,
            )
        finally:
            for env in world.envs.unwrapped.envs:
                u = env.unwrapped
                if getattr(u, "_renderer", None) is not None:
                    u._renderer.close()
                    u._renderer = None
            world.close()
    first = np.array([x["first_hit"] for x in logs])
    out = dict(
        task=task,
        split="native_h",
        eval_seed=seed,
        n=n,
        history=False,
        budget=BUDGET[task],
        commit=COMMIT,
        offset=LABEL[task],
        batch=batch,
        task_file_sha256=FILES[task][1],
        policy=policy.meta,
        elapsed=time.monotonic() - t,
        successes=int((first > 0).sum()),
        success=float(100 * (first > 0).mean()),
        first_plan=float(100 * ((first > 0) & (first <= COMMIT)).mean()),
        mean_actions=float(np.where(first, first, BUDGET[task]).mean()),
        outcomes=logs,
    )
    if limit is None:
        save_result(f"results/native_h/{task}/{tag}_s{seed}.json", out)
    print("H native", task, seed, out["successes"], n, out["elapsed"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tasks", nargs="+", choices=FILES)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--device")
    p.add_argument("--tag", default="fiber")
    p.add_argument("--batch", type=int, default=5)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    torch.set_num_threads(2)
    for task in a.tasks:
        for seed in a.seeds:
            run(
                task,
                seed,
                a.batch,
                a.device or ("cpu" if task in ("ant", "fourroom") else "cuda"),
                a.tag,
                a.limit,
            )
