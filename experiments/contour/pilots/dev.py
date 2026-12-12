"""Try short-horizon policies on a dedicated development sample."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.replication.design import COUNT, errors, generate
from experiments.replication.run import (
    Body,
    Camera,
    Inputs,
    Renderer,
    Simulator,
    replay,
    score,
    simulate,
)
from experiments.transfer.planners import Controller

from .policy import Contour
from .survey import DEVELOPMENT


@torch.no_grad()
def study(arms, n=16, draw=DEVELOPMENT, seed=0, save=False):
    settings, tables = generate(draw, n)
    torch.set_num_threads(2)
    t0 = time.monotonic()
    for arm in arms:
        name, _, ablation = arm.partition("/")
        ck = f"models/pro_{seed}.pt"
        policy = (
            Controller(COUNT, "cuda", ck, ablation or "fiber")
            if name == "base"
            else Contour(COUNT, "cuda", ck, name, ablation or "fiber")
        )
        histories = []
        for j, (s, tasks) in enumerate(zip(settings, tables, strict=True)):
            body = Body(**s["body"])
            sim = Simulator(body, COUNT, "cuda")
            canvas = Renderer(body, Camera(**s["camera"]), "cuda")
            worker = Inputs(policy, "rectified", s["rng"])
            _, r = simulate(sim, canvas, worker, tasks)
            worker.collect(r)
            replay(sim, tasks, r)
            out = score(tasks, body, r)
            dist, angle = errors(tasks, body, r["pose"])
            hist = [
                out["solved"],
                np.sum(np.asarray(out["first"]) > 0),
                np.mean(dist[:, 15]),
                np.mean(np.degrees(angle[:, 15])),
            ]
            histories.append(hist)
            if save:
                folder = (
                    Path("results/contour-dev")
                    / f"{draw}_{arm.replace('/', '-').replace(':', '-')}_s{seed}"
                )
                folder.mkdir(exist_ok=True, parents=True)
                if hasattr(policy, "geometry"):
                    r["geometry"] = policy.geometry.cpu().numpy()
                np.savez_compressed(folder / f"trial{j:02d}.npz", **r, **out)
        h = np.array(histories)
        print(
            f"{arm} fit {seed} @ {draw} {h[:, 0].sum():.0f}/{n * COUNT} = {h[:, 0].mean() * 100 / COUNT:.2f}% ever {h[:, 1].mean() * 100 / COUNT:.2f}% d16 {h[:, 2].mean():.1f} a16 {h[:, 3].mean():.1f} by group {h[:, 0].astype(int).tolist()} {time.monotonic() - t0:.1f}s",
            flush=True,
        )
        del policy
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--draw", type=int, default=DEVELOPMENT)
    p.add_argument("--save", action="store_true")
    study(**vars(p.parse_args()))
