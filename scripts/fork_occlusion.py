"""Development diagnosis with matched commands before an unreliable pick.

At the first attempted pick where the learned image reader's missing
probability exceeds 0.9, reconstruct *both* continuations from that same
visual scan. The restart is common to both. The only intervention is the
activation of short-term object memory. Neither branch sees reference poses.
"""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import gymnasium as gym
import numpy as np
import torch

from fiber.evaluate import save_result
from fiber.multi.bench import Frame, close, nc, seed_for
from fiber.multi.large import make
from fiber.multi.memory import TrackedFiber

ROOT = Path("results/multi/octuple")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def continuation(record, method, common_frames):
    seed = record["seed"]
    assert seed == seed_for("dev", record["task_id"], record["index"])
    policy = TrackedFiber(8, 0, strategy=method)
    actions = np.array(record["actions"], np.float32)
    assert digest(actions) == record["actions_sha256"]
    # CubeEnv builds a fresh unseeded action Box for each of two random
    # settling controls during reset, even given the same episode seed.
    # Replay just those draws with a common RNG in this diagnostic. Both
    # the benchmark code and all live actions stay unchanged.
    draw = np.random.default_rng([886177, seed])
    sample = gym.spaces.Box.sample

    def common(box, *args, **kw):
        box.seed(int(draw.integers(2**31)))
        return sample(box, *args, **kw)

    with patch.object(gym.spaces.Box, "sample", common):
        env = make(8, seed)
    try:
        with patch.object(gym.spaces.Box, "sample", common):
            obs, info = env.reset(
                seed=seed, options={"task_id": record["task_id"], "render_goal": True}
            )
        # Independent EGL contexts can differ slightly in antialiasing.
        # Share exactly one sensor stream before divergence and verify
        # that the physical state itself agrees across replays.
        goal = common_frames.setdefault("goal", info["goal_rendered"].copy())
        target = nc.goal_xyz(info["goal"].astype(np.float32)).reshape(8, 3)
        scans = {m["step"]: m for m in record["moves"]}
        prior = None
        policy.reset()
        for t, a in enumerate(actions):
            if t in scans:
                item = scans[t]
                if t not in common_frames:
                    common_frames[t] = env.unwrapped.render(camera="front_pixels").copy()
                frame = common_frames[t]
                x, beta, std, p = policy.reader.decode(frame)
                j = item["block"]
                if p[j, 4] > 0.9:
                    break
                policy.memory.filter(x, beta, std, p)
                policy.attempts[j] += 1
                prior = item
            if prior is not None and t and a[-1] < 0 and actions[t - 1, -1] > 0:
                policy.memory.moved(prior["block"], prior["dest"])
            obs, _, term, trunc, info = env.step(a)
            assert not term and not trunc
        else:
            raise ValueError("no unreliable pick")
        start = t
        import mujoco

        base = env.unwrapped
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        integration = np.zeros(mujoco.mj_stateSize(base._model, spec))
        mujoco.mj_getState(base._model, base._data, integration, spec)
        sim_digest = digest(integration)
        view = digest(frame)
        goal_view = digest(goal)
        arm = digest(obs[:19])
        cached = policy.memory.xyz[j].copy()
        old = x[j].copy()
        assert np.isfinite(cached).all()
        # Both variants begin at the same scan, after the initial observe delay.
        policy.duration = 2
        post = []
        images = []
        for t in range(start, 1500):
            if t > start:
                frame = env.unwrapped.render(camera="front_pixels")
            a = np.clip(
                np.asarray(
                    policy(Frame(frame, goal, obs[:19].astype(np.float32), target)), np.float32
                ),
                -1,
                1,
            )
            if not post:
                assert policy.block == j
            if (t - start) % 5 == 0:
                images.append(frame)
            post.append(a)
            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
        assert term or trunc
        folder = ROOT / "diagnosis" / "fork" / str(seed)
        folder.mkdir(exist_ok=True, parents=True)
        post = np.stack(post)
        out = dict(
            method=method,
            seed=seed,
            prefix=start,
            block=int(j),
            raw=old.tolist(),
            cache=cached.tolist(),
            source=policy.log[0]["source"],
            sim_digest=sim_digest,
            prefix_digest=digest(actions[:start]),
            view_digest=view,
            goal_view_digest=goal_view,
            arm_digest=arm,
            target_digest=digest(target),
            posterior_missing=float(p[j, 4]),
            success=bool(info["success"]),
            steps=t + 1,
            remaining_at_hit=1500 - (t + 1),
            new_actions=len(post),
            grasp_misses=policy.grasp_misses,
            log=policy.log,
            post_sha=digest(post),
            post=post.tolist(),
        )
        np.save(folder / (method + ".npy"), np.stack(images))
        save_result(folder / (method + ".json"), out)
        return out
    finally:
        close(env)


def main():
    src = json.loads((ROOT / "dense0_s0_dev.json").read_text())
    assert src["split"] == "dev"
    for record in src["outcomes"]:
        if record["success"]:
            continue
        common_frames = {}
        a, b = [continuation(record, method, common_frames) for method in ("base", "memory")]
        for field in (
            "seed",
            "prefix",
            "block",
            "raw",
            "cache",
            "prefix_digest",
            "sim_digest",
            "view_digest",
            "goal_view_digest",
            "arm_digest",
            "target_digest",
        ):
            assert a[field] == b[field], ("fork mismatch", field, a[field], b[field])
        print(
            a["seed"],
            "fork at",
            a["prefix"],
            "same image, arm, targets, and original controls",
            "base",
            a["success"],
            a["steps"],
            "memory",
            b["success"],
            b["steps"],
            b["source"],
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    main()
