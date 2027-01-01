"""Native-task success of two frozen shared controllers across four visual environments.

Task identity and final success are available only to the simulation harness.
"""

import argparse
import hashlib
import os
import random
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import omni_v12_paired_external as source
from .omni_v12_cache import file_digest, save_json

gym = source.gym
read = source.read
policy = source.policy
TASKS = source.TASKS
SEED = 3741557
REPEATS = 2
WORKERS = 5
OUT = source.OUT.parent / "native_visual"
MODES = ["replay", "absolute", "self_goal"]
ARMS = ["zero", "random"] + [f"{k}_{s}" for s in policy.fit.SEEDS for k in MODES]


def controllers():
    path = source.OUT / "plan_0.json"
    spec = read(path)
    assert spec["code"] == file_digest(Path(source.__file__)) and spec["architecture"] == file_digest(
        Path(policy.policy.__file__)
    )
    result = {}
    for fit in policy.fit.SEEDS:
        for k in MODES[:2]:
            folder = policy.fit.parent.OUT if (fit == 42 and k == "absolute") else policy.fit.OUT / str(fit)
            file = folder / f"{k}_2000.pt"
            assert file_digest(file) == spec["weights"][str(fit)][k]
            state = torch.load(file, weights_only=True, map_location="cpu")
            assert state["step"] == 2000 and state["mode"] == k and state["seed"] == policy.fit.SEEDS[fit]
            net = policy.policy.Model()
            net.load_state_dict(state["state"], strict=True)
            result[f"{k}_{fit}"] = net.eval().requires_grad_(False)
        result[f"self_goal_{fit}"] = result[f"absolute_{fit}"]
    return result, spec["weights"]


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


class Controller:
    def __init__(self, net, g, axes):
        self.net = net
        self.goal = g
        self.axes = axes
        self.x = None

    def block(self, image):
        x = source.image(image)
        if self.x is None:
            self.x, self.target = self.net.encoder(
                torch.from_numpy(np.stack((x, source.image(self.goal))))
            ).split(1)
            previous = self.x
            self.last = self.x.new_zeros(1, 4, 8)
            self.mask = self.x.new_zeros(1, 8)
            self.mask[:, : self.axes] = 1
            visible = 0.0
        else:
            previous = self.x
            self.x = self.net.encoder(torch.from_numpy(x[None]))
            visible = 1.0
        self.last = self.net(
            previous, self.x, self.target, self.last, self.mask, self.x.new_full((1, 1), visible), "chord"
        )
        return self.last[0, :, : self.axes].contiguous().numpy()


def reset(env, seed, goal):
    random.seed(seed)
    np.random.seed(seed)
    original = gym.spaces.Box.sample
    rng = np.random.default_rng(seed)

    def sample(box, *args, **kwargs):
        box.seed(int(rng.integers(0, 2**31)))
        return original(box, *args, **kwargs)

    with patch.object(gym.spaces.Box, "sample", sample):
        x, info = env.reset(seed=seed, options={"task_id": goal})
    g = info["goal"]
    assert x.shape == g.shape == (64, 64, 3) and x.dtype == g.dtype == np.uint8
    return np.stack([x, g])


def rollout(env, mode, model, pair, noise, d):
    x, g = pair
    if model is not None:
        actor = Controller(model, x if mode.startswith("self_goal") else g, d)
    gen = np.random.default_rng(noise)
    tape = []
    frames = []
    scores = []
    tic = time.monotonic()
    inference = 0.0
    while True:
        if len(tape) % 4 == 0:
            frames.append(digest(x))
            t = time.perf_counter()
            if model is not None:
                u = actor.block(x)
            elif mode == "zero":
                u = np.zeros((4, d), np.float32)
            else:
                u = gen.uniform(-1, 1, (4, 8)).astype(np.float32)[:, :d]
            inference += time.perf_counter() - t
            assert u.dtype == np.float32 and np.abs(u).max() <= 1 and u.shape == (4, d)
        cmd = u[len(tape) % 4].copy()
        tape.append(cmd)
        x, _, term, cut, info = env.step(cmd.copy())
        scores.append(float(info["success"]))
        if term or cut:
            break
        assert len(tape) < env.spec.max_episode_steps
    a = np.stack(tape)
    assert np.isfinite(scores).all()
    return dict(
        actions=a.tolist(),
        sha=digest(a),
        terminal=bool(term),
        cut=bool(cut),
        frames=frames,
        last=digest(x),
        success=scores[-1],
        first=next((j + 1 for j, s in enumerate(scores) if s), 0),
        peak=max(scores),
        seconds=time.monotonic() - tic,
        inference=inference,
    )


def case(env, models, i, j, w, renderer):
    key, noise = np.random.SeedSequence([SEED, i, j]).generate_state(2).tolist()
    d = env.action_space.shape[0]
    assert 1 <= d <= 8 and np.all(env.action_space.high == 1) and np.all(env.action_space.low == -1)
    out = dict(
        keys=[key, noise], i=i, j=j, goal=w + 1, axes=d, horizon=env.spec.max_episode_steps, renderer=renderer
    )
    diag = []
    rows = {}
    tic = time.monotonic()
    for arm in ARMS:
        pair = reset(env, key, w + 1)
        if not diag:
            first = pair.copy()
            out["initial"], out["target"] = map(digest, first)
        diff = abs(pair.astype(np.int16) - first)
        diag.append([int(diff.max()), float(diff.mean())])
        if diff.max() > 1 or diff.mean() >= 0.01:
            out.update(rejected=arm)
            break
        rows[arm] = rollout(env, arm, models.get(arm), first.copy(), noise, d)
        print(
            f"{w} {j} {i} {arm} {len(rows[arm]['actions'])} {rows[arm]['success']} {time.monotonic() - tic:.1f}",
            flush=True,
        )
    return dict(**out, checks=diag, rows=rows, seconds=time.monotonic() - tic)


@torch.inference_mode()
def run():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=int, choices=range(WORKERS), required=True)
    w = p.parse_args().worker
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    models, hashes = controllers()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"plan_{w}.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        source=file_digest(Path(source.__file__)),
        controller=file_digest(Path(policy.__file__)),
        architecture=file_digest(Path(policy.policy.__file__)),
        weights=hashes,
        parent=file_digest(source.OUT / "plan_0.json"),
        tasks=TASKS,
        arms=ARMS,
        repeats=REPEATS,
        workers=WORKERS,
        seed=SEED,
        threads=os.environ["LP_NUM_THREADS"],
        versions={k: version(k) for k in ["ogbench", "gymnasium", "mujoco", "torch"]},
        criterion="Primary outcome is final info success at native termination or truncation. Five preset tasks and two fresh resets each per environment. Evaluate zero, uniform commands and three frozen nine-source Replay and Absolute fits. Self-goal supplies the starting image as target to Absolute. Initial and target image checks pair whole groups across controllers. The policy receives only images, its own action history and active axes. One controller for every environment per fit. No adaptation or native state inputs. This small screen tests transfer, separate from standard offline training with per-environment data.",
    )
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    for cycle in range(REPEATS):
        i = cycle * WORKERS + w
        for j, t in enumerate(TASKS):
            dest = OUT / t / f"case_{i:03}.json"
            dest.parent.mkdir(exist_ok=True, parents=True)
            if dest.exists():
                assert read(dest)["plan"] == lock
                continue
            env = gym.make(t)
            try:
                assert env.unwrapped.num_tasks == 5
                env.reset(seed=3141777, options={"task_id": 1})
                from OpenGL import GL

                GL.glGetError()
                renderer = GL.glGetString(GL.GL_RENDERER).decode()
                assert "llvmpipe" in renderer
                data = case(env, models, i, j, w, renderer)
                save_json(dest, dict(plan=lock, task=t, **data))
            finally:
                env.close()
                for k, v in tuple(vars(env.unwrapped).items()):
                    if k.endswith("renderer") and hasattr(v, "close"):
                        v.close()


if __name__ == "__main__":
    run()
