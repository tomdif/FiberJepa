"""Independent PushT re-score including persistence, and goal-swap negative control."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_hjepa_compare import DATA, TASKS
from .omni_v12_hjepa_egress import OUT, actor, locked


def score(state, goal):
    pos = np.linalg.norm(state[:4] - goal[:4])
    delta = state[4] - goal[4]
    angle = np.abs(np.arctan2(np.sin(delta), np.cos(delta)))
    return (float(pos), float(angle), bool(pos < 20 and angle < np.pi / 9))


def pixels(item, j):
    return item["pixels"][j].permute(1, 2, 0).contiguous().numpy().copy()


def run(seed, kind):
    import cv2
    from stable_worldmodel.envs.pusht.env import PushT

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    locked("pusht")
    plan = OUT / "pusht/plan.json"
    raw = torch.load(DATA / TASKS["pusht"][1], weights_only=True, map_location="cpu")["data"]
    policy, _ = actor("pusht", seed)
    root = OUT / "replay" / f"{kind}_{seed}"
    root.mkdir(exist_ok=True, parents=True)
    config = dict(
        plan=file_digest(plan),
        source=file_digest(Path(__file__)),
        kind=kind,
        seed=seed,
        shift=19 if kind == "swap" else 0,
    )
    cfg = root / "design.json"
    if cfg.exists():
        assert read(cfg) == config
    else:
        save_json(cfg, config)
    env = PushT()
    try:
        for i, r in enumerate(raw):
            orig = OUT / f"pusht/s{seed}/task_{i:02d}.json"
            trial = read(orig)
            assert trial["protocol"] == file_digest(plan)
            x = pixels(r, 0)
            goal_image = pixels(r, -1)
            assert hashlib.sha256(x.tobytes() + goal_image.tobytes()).hexdigest() == trial["inputs"]
            initial = r["state"][0].numpy()
            goal = r["state"][-1].numpy()
            env.reset(seed=i + 1089)
            env._set_state(initial.copy())
            env._set_goal_state(goal.copy())
            start = score(env._get_obs(), goal)
            alt = pixels(raw[(i + config["shift"]) % 50], -1)
            if kind == "swap":
                assert not np.array_equal(alt, goal_image)
            policy.reset(alt)
            log = []
            actions = []
            queue = []
            for j in range(90):
                if kind == "logged":
                    u = np.asarray(trial["actions"][j], dtype=np.float32)
                else:
                    if not queue:
                        queue = list(policy.decide(x if j == 0 else env.render()))
                    u = queue.pop(0)
                actions.append(u.tolist())
                obs, _, done, trunc, _ = env.step(u)
                record = score(obs["state"], goal)
                assert record[-1] == bool(done) and not trunc
                log.append(record)
            hits = np.flatnonzero([q[-1] for q in log])
            first = int(hits[0] + 1) if len(hits) else 0
            result = dict(
                i=i,
                design=file_digest(cfg),
                original=file_digest(orig),
                initial=start,
                first=first,
                previous=trial["step"],
                final=log[-1][-1],
                trace=log,
                actions=actions,
            )
            dest = root / f"test_{i:02d}.json"
            if dest.exists():
                assert read(dest)["first"] == first
            else:
                save_json(dest, result)
            if first != trial["step"] and kind == "logged":
                print("drift", i, first, trial["step"])
            if (i + 1) % 10 == 0:
                print(seed, kind, i + 1, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=[3072, 3073, 3074], required=True)
    p.add_argument("--kind", choices=["logged", "swap", "live"], required=True)
    a = p.parse_args()
    run(a.seed, a.kind)
