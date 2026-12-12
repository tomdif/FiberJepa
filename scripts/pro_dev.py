"""Rapid internal development only. Official reports always use the isolated grade process."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from jepa_dojo.pusht_pro import grade
from jepa_dojo.pusht_pro import tasks as T
from jepa_dojo.pusht_pro.render_fast import FastRenderer

from fiber.evaluate import sha
from fiber.pro.policy import make_policy


@torch.no_grad()
def assess(name, n=100, arg=None, ids=None, seed=None, steps=300, device="cuda"):
    start = time.monotonic()
    task, signature = grade.task_set("dev", n, seed)
    if ids:
        assert max(ids) < n
    else:
        ids = list(range(n))
    n = len(ids)
    out = Path("results/pro/dev") / name
    out.parent.mkdir(exist_ok=True, parents=True)
    assert not out.with_suffix(".json").exists()
    task = {k: v[ids].to(device) for k, v in task.items()}
    sim = grade.make_sim(n, device, "warp")
    renderer = FastRenderer(224, device=device)
    pos = task["start_pusher"]
    vel = torch.zeros_like(pos)
    pose = task["start_block"]
    judge = T.Judge(task["goal_block"])
    policy = make_policy(n, device, arg)
    policy.reset(renderer.render(task["goal_pusher"], task["goal_block"]))
    print("prepared", n, signature, time.monotonic() - start, flush=True)
    record = []
    for t in range(steps):
        img = renderer.render(pos, pose)
        a = policy.act(img)
        assert a.shape == (n, 2) and torch.isfinite(a).all() and a.abs().amax() <= 1.0
        a = torch.where(judge.solved[:, None], 0.0, a)
        record.append(torch.cat([policy.xyz, a, policy.expires[:, None]], -1))
        pos, vel, pose = sim.step(pos, vel, pose, a)
        judge.update(pose)
        if (t + 1) % 25 == 0 or t in [0, 4, 9]:
            print(
                t + 1,
                int(judge.solved.sum()),
                "elapsed",
                round(time.monotonic() - start, 2),
                flush=True,
            )
        if judge.solved.all():
            break
    solved = judge.solved.cpu().numpy()
    fail = np.array(ids)[~solved].tolist()
    times = judge.solved_at.cpu().numpy()
    print("misses", fail, flush=True)
    data = dict(
        label="in-process RGB, FastRenderer for development only",
        args=arg,
        steps=steps,
        elapsed=time.monotonic() - start,
        n=n,
        signature=signature,
        selection=ids,
        seed=seed,
        solved=int(solved.sum()),
        times=times.tolist(),
        misses=fail,
        model=sha(
            dict(v.split("=", 1) for v in (arg or "").split(",") if v).get(
                "path", "models/pro_0.pt"
            )
        ),
        source={str(p): sha(p) for p in Path("fiber/pro").glob("*.py")},
    )
    np.savez_compressed(
        out.with_suffix(".npz"),
        records=torch.stack(record).cpu().numpy(),
        goal=policy.goal.cpu().numpy(),
        ids=ids,
        times=times,
        solved=solved,
    )
    out.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--arg")
    p.add_argument("--ids", nargs="+", type=int)
    p.add_argument("--seed", type=int)
    assess(**vars(p.parse_args()))
