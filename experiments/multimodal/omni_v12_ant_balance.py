"""Whole-task OGBench RGB navigation with a learned stride controller and replay-derived routing."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_ant_stride as stride
from .omni_v10_antmaze_local_gait_test import ENV_NAME
from .omni_v12_ant_rhythm import Vision
from .omni_v12_ant_route import Route
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read


class Walker:
    def __init__(self, model, eye, graph, ahead, gain):
        self.model = model.eval()
        self.eye = eye
        self.graph = graph
        self.ahead = ahead
        self.gain = gain

    def reset(self, goal):
        self.goal = self.eye(goal)
        self.graph.focus(self.goal)
        self.prev = None
        self.trace = []
        self.hist = torch.zeros((1, 10, 8))
        self.random = np.random.default_rng(61818)
        self.kick = 0

    @torch.inference_mode()
    def decide(self, rgb):
        z = self.eye(rgb)
        visual = self.model.encode(torch.from_numpy(rgb[16:48, 16:48].copy())[None])
        if self.prev is None:
            self.prev = visual, z
        last, old = self.prev
        self.prev = visual, z
        target, d = self.graph.guide(z, self.ahead)
        vec = torch.tensor((target - z)[None], dtype=torch.float32)
        vec *= min(1.0, self.ahead / max(1.0, float(vec.norm())))
        velocity = torch.tensor((z - old)[None], dtype=torch.float32)
        h = self.model.observe(visual, last, self.hist, velocity)
        u = (self.model.decide(h, vec) * self.gain).clamp(-1.0, 1.0)
        if len(self.trace) >= 6:
            xy = np.array([x["z"] for x in self.trace[-6:]])
            if np.linalg.norm(z - xy[0]) < 2.8 and self.kick <= 0:
                self.kick = 2
        if self.kick > 0:
            # Escape zero-torque equilibria and wall contact. All pulses count.
            u = torch.from_numpy(self.random.uniform(-1.0, 1.0, (1, 5, 8)).astype("float32"))
            self.kick -= 1
        self.hist = torch.cat([self.hist[:, 5:], u], 1)
        self.trace.append(dict(z=z.tolist(), dist=d, target=target.tolist()))
        return u[0].numpy()


def run(a):
    import ogbench

    torch.set_num_threads(1)
    p = stride.ROOT_A
    video = p / "route_dev/video.npz"
    path = p / a.name / f"model_{a.steps}.pt"
    digest = file_digest(path)
    assert read(path.with_name(f"weights_{a.steps}.json"))["sha"] == digest
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["spec"]["source"] == file_digest(Path(stride.__file__))
    model = stride.Stride()
    model.load_state_dict(ck["state"])
    with np.load(video) as data:
        graph = Route(data["z"])
    actor = Walker(model, Vision(ck["spec"]["spec"]), graph, a.ahead, a.gain)
    out = p / a.out
    out.mkdir(exist_ok=True, parents=True)
    cfg = dict(
        source=file_digest(Path(__file__)),
        model=digest,
        video=file_digest(video),
        args=vars(a),
        reps=a.reps,
        horizon=1000,
        env=ENV_NAME,
    )
    lock = out / "route_plan.json"
    if lock.exists():
        assert read(lock) == cfg
    save_json(lock, cfg)
    env = ogbench.make_env_and_datasets(ENV_NAME, env_only=True)
    try:
        for rep in range(a.reps):
            for task in range(1, 6):
                seed = a.seed + 100 * task + rep
                path = out / f"route_{task}_{seed}.json"
                if path.exists():
                    continue
                np.random.seed(seed)
                env.action_space.seed(seed)
                rgb, info = env.reset(seed=seed, options={"task_id": task})
                sha = hashlib.sha256(rgb.tobytes() + info["goal"].tobytes()).hexdigest()
                actor.reset(info["goal"])
                frames = []
                times = []
                for t in range(1000):
                    if t % 5 == 0:
                        if t % 100 == 0:
                            frames.append(rgb.copy())
                        tic = time.perf_counter()
                        u = actor.decide(rgb)
                        times.append((time.perf_counter() - tic) * 1000)
                    rgb, _, term, trunc, info = env.step(u[t % 5])
                    if term or trunc or info["success"]:
                        break
                win = int(info["success"])
                if rep == 0:
                    import cv2

                    cv2.imwrite(
                        str(path.with_suffix(".png")), np.concatenate(frames + [rgb.copy()], 1)[:, :, ::-1]
                    )
                dt = [x["dist"] for x in actor.trace]
                print(a.out, task, seed, win, t + 1, np.round([dt[0], min(dt), dt[-1]], 1), flush=True)
                save_json(
                    path,
                    dict(
                        task=task,
                        seed=seed,
                        success=win,
                        steps=t + 1,
                        inputs=sha,
                        goal=actor.goal.tolist(),
                        trace=actor.trace,
                        query_ms=times,
                    ),
                )
    finally:
        for x in tuple(vars(env.unwrapped).values()):
            if type(x).__name__ == "Renderer" and hasattr(x, "close"):
                x.close()
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=805000)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--steps", type=int, default=8500)
    p.add_argument("--ahead", type=float, default=14)
    p.add_argument("--gain", type=float, default=1.18)
    p.add_argument("--name", default="stride_s0")
    p.add_argument("--out", default="walk_dev")
    run(p.parse_args())
