"""Independent scoring check through Stable WorldModel World.evaluate.

Use the released eval YAML and transform, the real World/WorldModelPolicy,
the exact first 50 starts, and no early previous action for any model.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import stable_worldmodel as swm
import torch
import yaml
from sklearn.preprocessing import StandardScaler
from torchvision.transforms import v2

from fiber.data import FILE_NAMES, Archive
from fiber.evaluate import Observations, plan_observed, save_result, sha
from fiber.lewm import HASHES, get_reference
from fiber.neural import NeuralPolicy
from fiber.push import PushPolicy
from fiber.push import load as load_push
from fiber.reach import ReachPolicy
from fiber.room import RoomPolicy
from fiber.room import load as load_room


def standard(task, device, seed):
    if task == "pusht":
        ck = f"models/push_{seed}.pt"
        p = PushPolicy(load_push(ck, device), n=192, iters=10, slack=2.0, startup=1.6, edge=True)
        p.meta.update(seed=seed, ckpt=sha(ck))
        return p
    if task == "tworoom":
        ck = f"models/room_{seed}.pt"
        p = RoomPolicy(load_room(ck))
        p.meta.update(seed=seed, ckpt=sha(ck))
        return p
    if task == "reacher":
        return ReachPolicy(f"models/reach_{seed}.pt", "cpu", landing=True)
    if task == "cube":
        return NeuralPolicy(f"models/neural_cube_{seed}.pt", device)


class ImageAgent:
    def __init__(self, agent):
        self.agent = agent
        self.i = 0

    def set_env(self, env):
        self.hist = np.zeros((env.num_envs, 5, env.single_action_space.shape[-1]), np.float32)
        self.n = env.num_envs
        self.memory = [None] * self.n

    def get_action(self, info, **kwargs):
        if not self.i % 25:
            # Only feed live observations to the agent.
            idx = np.flatnonzero(
                ~np.array(info.get("terminated", np.zeros(self.n)), bool).reshape(-1)
            )
            if len(idx):
                obs = Observations(
                    info["pixels"][idx, -1].copy(),
                    info["goal"][idx, -1].copy(),
                    self.hist[idx].copy(),
                    bool(self.i),
                )
                block = plan_observed(self.agent, obs, self.memory, idx)
                self.queue = np.zeros((self.n, 25, self.hist.shape[2]), np.float32)
                self.queue[idx] = block
                self.hist[idx] = block[:, -5:]
        a = self.queue[:, self.i % 25]
        self.i += 1
        return a


class Recording:
    def __init__(self, base, world):
        self.base = base
        self.world = world
        self.first = np.zeros(world.num_envs, dtype=np.int64)
        self.i = 0

    def set_env(self, env):
        self.base.set_env(env)

    def tick(self):
        term = self.world.terminateds
        if term is not None:
            self.first[term & (self.first == 0)] = self.i

    def get_action(self, info, **kw):
        self.tick()
        act = self.base.get_action(info, **kw)
        self.i += 1
        return act


@torch.inference_mode()
def evaluate_native(task, agent, seed=0, device="cuda", n=50, ev=42, d=25, budget=50):
    cfg = yaml.safe_load(Path("research/le-wm/config/eval", task + ".yaml").read_text())
    cfg["world"].update(num_envs=n, max_episode_steps=2 * budget)
    with Archive(task) as db:
        ep = db.episodes
        rows = ep.public(n, ev, d)
    dataset = swm.data.HDF5Dataset(
        path=Path("data") / FILE_NAMES[task], keys_to_cache=cfg["dataset"]["keys_to_cache"]
    )
    if agent == "lewm":
        process = {}
        for col in cfg["dataset"]["keys_to_cache"]:
            ar = dataset.get_col_data(col)
            process[col] = StandardScaler().fit(ar[~np.isnan(ar).any(1)])
            if col != "action":
                process["goal_" + col] = process[col]
        transform = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                v2.Resize(224),
            ]
        )
        model = get_reference(task, device)
        solver = swm.solver.CEMSolver(
            model=model,
            batch_size=1,
            num_samples=300,
            var_scale=1.0,
            n_steps=30,
            topk=30,
            device=device,
            seed=ev,
        )
        base = swm.policy.WorldModelPolicy(
            solver=solver,
            config=swm.PlanConfig(**cfg["plan_config"]),
            process=process,
            transform={"pixels": transform, "goal": transform},
        )
        meta = dict(model="LeWM", seed=ev, ckpt=HASHES[task])
    else:
        if agent == "covered":
            assert task == "pusht" and d == 25
            from fiber.posterior import PosteriorPush

            p = PosteriorPush(
                f"models/push_{seed}.pt",
                f"models/contact_{seed}.pt",
                flow=f"models/path_{seed}.pt",
                hidden=None,
                weight=0.0,
                n=256,
                iters=12,
                schedule=[25],
                commit=25,
                sweep=True,
                risk=1.0,
                rate=1.0,
                direct=True,
                device=device,
                rank=64,
            )
        elif agent == "bridge":
            assert task == "pusht" and d == 25
            from fiber.population import PopulationPolicy

            p = PopulationPolicy(
                f"models/push_{seed}.pt",
                device=device,
                n=256,
                iters=12,
                schedule=(25,),
                commit=25,
                sweep=True,
                rate=1.0,
                flow=f"models/path_{seed}.pt",
            )
        else:
            p = standard(task, device, seed)
        meta = p.meta
        base = ImageAgent(p)
    print(task, agent, ev, n, d, budget, flush=True)
    t = time.monotonic()
    world = swm.World(**cfg["world"], image_shape=(224, 224))
    try:
        monitor = Recording(base, world)
        world.set_policy(monitor)
        result = world.evaluate(
            dataset=dataset,
            episodes_idx=ep.ep[rows].tolist(),
            start_steps=ep.st[rows].tolist(),
            goal_offset=d,
            eval_budget=budget,
            callables=cfg["eval"]["callables"],
        )
        monitor.tick()
        elapsed = time.monotonic() - t
        first = monitor.first
        successes = np.asarray(result["episode_successes"], bool)
        assert np.array_equal(first > 0, successes)
        logs = [
            dict(
                row=int(r),
                episode=int(ep.ep[r]),
                start=int(ep.st[r]),
                success=bool(x),
                first_hit=int(k),
            )
            for x, k, r in zip(successes, first, rows)
        ]
        out = dict(
            task=task,
            split="native",
            n=n,
            eval_seed=ev,
            offset=d,
            budget=budget,
            commit=25,
            history=False,
            elapsed=elapsed,
            success=float(result["success_rate"]),
            successes=int(successes.sum()),
            policy=meta,
            mean_actions=float(np.where(first, first, budget).mean()),
            first_plan=float(((first > 0) & (first <= 25)).mean() * 100),
            outcomes=logs,
        )
        tag = agent if agent == "lewm" else f"{agent}_s{seed}"
        save_result(f"results/native/{task}/{tag}_d{d}_b{budget}_n{n}_e{ev}.json", out)
        print("Native", task, tag, int(successes.sum()), n, elapsed, flush=True)
    finally:
        world.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tasks", nargs="+", choices=FILE_NAMES)
    p.add_argument("--agent", choices=["fiber", "lewm", "bridge", "covered"], default="lewm")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ev", type=int, default=42)
    p.add_argument("--offset", type=int, default=25)
    p.add_argument("--budget", type=int, default=50)
    o = p.parse_args()
    torch.set_num_threads(2)
    for t in o.tasks:
        for seed in o.seeds if o.agent != "lewm" else [0]:
            evaluate_native(t, o.agent, seed, o.device, o.n, o.ev, o.offset, o.budget)
