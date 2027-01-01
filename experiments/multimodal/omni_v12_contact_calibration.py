"""Collect 24 short unlabeled contact probes per deployment context.
Retain commands and RGB only. No simulator state or outcomes train the model.
The harness uses the standard feasibility and stability screens at reset.
All support streams are independent of the development and scored queries.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_inertia as prior
from . import omni_v12_landing as landing
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_inertia_data import CACHE
from .omni_v12_stage import rotate, unit

ROOT = prior.OUT / "adapt"
OUT = CACHE / "adapt"


def gather(j):
    from . import omni_v10_pusht_screened_contact_test as screen

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    root = ROOT / f"c{j}"
    root.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    net, m = prior.load(3072)
    name, factory = screen.make_five_contact_worlds()[j]
    env = factory()
    rng = np.random.default_rng(181818 + j)
    try:
        manifest = screen.collect_screened_seeds(env, seed_start=18650000 + 2000 * j, n_keep=24)
        spec = dict(
            source=file_digest(Path(__file__)),
            manifest=manifest,
            model=m,
            context=j,
            world=name,
            budget=20,
            planner=file_digest(Path(landing.__file__)),
            screen=file_digest(Path(screen.__file__)),
        )
        plan = root / "plan.json"
        if plan.exists():
            assert read(plan) == spec
        else:
            save_json(plan, spec)
        for k, s in enumerate(manifest["accepted_seeds"]):
            path = OUT / f"c{j}_{k}.npz"
            info = root / f"probe_{k}.json"
            if info.exists():
                assert file_digest(path) == read(info)["sha"]
                continue
            x, g, _ = env.reset_task(seed=s)
            actor = landing.Landing(net, "tap")
            actor.start(x, g)
            seq = [x.copy()]
            commands = []
            span = rng.integers(2, 10)
            strength = rng.uniform(0.2, 0.95)
            axis = None
            for t in range(20):
                if t < 2 or k % 3 == 0:
                    a = actor.act(x)
                elif k % 3 == 1 and actor.view.ok:
                    z = actor.view.sense(x)
                    if z is None:
                        z = actor.view.previous
                    if axis is None:
                        axis = rotate(unit(z[2:4] - z[:2]), rng.uniform(-0.38, 0.38))
                    v = strength * axis if t < span + 2 else (-0.32 * axis if t == span + 2 else np.zeros(2))
                    a = (v @ actor.rot.T).clip(-1, 1)
                else:
                    if t % 4 == 2:
                        axis = rng.uniform(-1, 1, 2)
                    a = axis
                x, _, _ = env.step_policy_action(a)
                commands.append(a.copy())
                seq.append(x.copy())
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f, images=np.stack(seq), goal=g, actions=np.stack(commands))
            path.with_suffix(".tmp").replace(path)
            save_json(info, dict(sha=file_digest(path), plan=file_digest(plan), seed=s))
        print(name, "ready", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--context", type=int, required=True, choices=range(5))
    gather(p.parse_args().context)
