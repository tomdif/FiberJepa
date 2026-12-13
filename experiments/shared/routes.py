"""Development-only counterfactual replay of alternative first plans.

Every proposal is generated from images before the simulator sees it. This
uses more resets than the actual control task and never yields a policy score.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber.data import Archive
from fiber.evaluate import close_env, make_env
from fiber.shared.control import OnePolicy, Settings, evaluate_paths
from fiber.shared.interface import images, sha256
from fiber.shared.planner import alternatives

from .data import check
from .develop import SEED, starts
from .misses import gaps
from .pairs import save
from .public import build

OUT = Path("results/shared/routes")


@torch.inference_mode()
def propose(agent, rgb, goals):
    net, rule = agent.net, agent.rule
    x, goal = net.obs(
        torch.as_tensor(images(np.concatenate([rgb, goals])), device=agent.device)
    ).chunk(2)
    hist = x.new_zeros((len(x), 5, 5))
    m = net.observe(x, x, hist, x.new_zeros((len(x), 1)))
    plan, _ = net.path(x, goal, m, 5)
    if isinstance(agent, OnePolicy):
        bank = agent.candidates(x, goal, m, plan)
    else:
        bank = alternatives(plan, agent.noise[5])
    check(not rule.projection and not rule.pressure and not rule.patience, "Use common score")
    check(torch.allclose(bank.sum(-2), plan[:, None].sum(-2), atol=3e-5, rtol=0), "Endpoint")
    reference = evaluate_paths(net, Settings(), x, goal, m, bank)
    score = (
        evaluate_paths(net, rule, x, goal, m, bank) if isinstance(agent, OnePolicy) else reference
    )
    check(torch.isfinite(score).all(), "Nonfinite score")
    return {k: v.cpu().numpy() for k, v in dict(bank=bank, scores=score, latent=reference).items()}


def replay(db, rows, commands):
    """An oracle can look at every outcome. The real policy never can."""
    n, k, t, d = commands.shape
    check(d == 5 and t == 25, "Width")
    first = np.zeros((n, k), dtype=np.int16)
    error = np.zeros((n, k, 5), dtype=np.float32)
    minimum = np.zeros((n, k), dtype=np.float32)
    env = make_env(db.task)
    try:
        for i, row in enumerate(rows):
            target = db._f["state"][row + t].astype(np.float64)
            for j, path in enumerate(commands[i]):
                db.configure(env, int(row), t, SEED + i)
                best = np.inf
                for step, u in enumerate(path, 1):
                    obs, _, done, truncated, _ = env.step(u[:2].astype(np.float64))
                    check(not truncated, "Truncation")
                    v = gaps(target, obs["state"])
                    best = min(best, v[-1])
                    check(done == (v[-1] < 1), "Grading change")
                    if done:
                        first[i, j] = step
                        break
                minimum[i, j], error[i, j] = best, v
            if (i + 1) % 16 == 0:
                print("Rows", i + 1, flush=True)
    finally:
        close_env(env)
    return dict(first=first, error=error, minimum=minimum)


def inspect(model, rule, device, dest):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    path = dest / model.stem / (rule + ".npz")
    path.parent.mkdir(exist_ok=True, parents=True)
    check(not path.exists(), "Existing audit")
    policy = build(model, device, rule)
    with Archive("pusht") as db:
        rows = starts(db)
        panel = propose(policy, db.frames(rows), db.frames(rows + 25))
        outcomes = replay(db, rows, panel["bank"])
    save(
        path,
        dict(
            rows=rows,
            ckpt=np.frombuffer(bytes.fromhex(sha256(model)), dtype=np.uint8),
            **panel,
            **outcomes,
        ),
    )
    hit = outcomes["first"] > 0
    picked = panel["scores"].argmin(1)
    print(
        "base",
        hit[:, 0].sum(),
        "ranked",
        hit[np.arange(len(hit)), picked].sum(),
        "any",
        hit.any(1).sum(),
        "all fail",
        np.flatnonzero(~hit.any(1)).tolist(),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, default=Path("models/shared/shared_full_0.pt"))
    cli.add_argument("--rule", default="paths")
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--dest", type=Path, default=OUT)
    inspect(**vars(cli.parse_args()))
