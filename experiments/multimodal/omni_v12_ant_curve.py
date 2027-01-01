"""Infer independent texture wavelengths, then lead turns by part of a stride."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_ant_lane as lane
from . import omni_v12_ant_stride as stride
from .omni_v12_ant_lane import Route, Walker
from .omni_v12_ant_transfer import BASE, OUT_L, NormalizedEye
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_ogbench_cache import OUT

ENV_NAME = "visual-antmaze-large-stitch-v0"


class Curved:
    def __init__(self, z, lead):
        p = np.arange(25.0, 45.0, 0.05)
        # The walls make free-space occupancy periodic on each axis.
        peaks = [p[np.abs(np.exp(2j * np.pi * x[:30000, None] / p).mean(0)).argmax()] for x in z.T]
        self.scale = np.mean(peaks) / np.array(peaks)
        self.graph = Route(z * self.scale)
        self.lead = lead
        print("map", peaks, self.scale)

    def focus(self, goal):
        self.graph.focus(self.scale * goal)
        self.last = None

    def guide(self, z, ahead):
        p = z * self.scale
        v = p - self.last if self.last is not None else np.zeros(2)
        self.last = p
        target, d = self.graph.guide(p, ahead)
        if self.lead:
            g = self.graph
            i = int(g.tree.query(p)[1])
            if i != g.end:
                nxt = int(g.pred[i])
                vec = (g.nodes[nxt] - g.nodes[i]) / g.pitch
                u = p - g.nodes[i]
                along = u @ vec
                lateral = u - along * vec
                cross = v - (v @ vec) * vec
                # On leaving a bend, absorb lateral drift. Ramp up speed as the
                # predicted next footfall clears the inner corner.
                correction = np.clip(cross, -6.0, 6.0) * 0.65
                error = np.linalg.norm(lateral + correction)
                length = np.clip(along + ahead - 0.95 * error, 0.065 * g.pitch, g.pitch)
                target = g.nodes[i] + vec * length - correction
        return target / self.scale, d


def evaluate(a):
    import ogbench

    torch.set_num_threads(1)
    p = OUT
    video = BASE / "large_rgb_only.npz"
    desc = read(OUT_L / "map.json")
    assert desc["sha"] == file_digest(video) and desc["components"] == 1
    assert desc["script"] == file_digest(Path(__file__).with_name("omni_v12_ant_transfer.py"))
    path = p / a.name / f"model_{a.steps}.pt"
    digest = file_digest(path)
    assert read(path.with_name(f"weights_{a.steps}.json"))["sha"] == digest
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["spec"]["source"] == file_digest(Path(stride.__file__))
    model = stride.Stride()
    model.load_state_dict(ck["state"])
    with np.load(video) as data:
        graph = Route(data["z"]) if a.mode == "base" else Curved(data["z"], a.mode in ["curve", "drive"])
    actor = Walker(model, NormalizedEye(desc["spec"], ck["spec"]["spec"]), graph, a.ahead, a.gain)
    out = OUT_L / a.out
    out.mkdir(exist_ok=True, parents=True)
    cfg = dict(
        graph=file_digest(Path(lane.__file__)),
        archive=file_digest(OUT / "dataset.json"),
        target_map=file_digest(OUT_L / "map.json"),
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
                times = []
                for t in range(1000):
                    if t % 5 == 0:
                        tic = time.perf_counter()
                        u = actor.decide(rgb)
                        times.append((time.perf_counter() - tic) * 1000)
                    rgb, _, term, trunc, info = env.step(u[t % 5])
                    if term or trunc or info["success"]:
                        break
                win = int(info["success"])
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
    p.add_argument("--fit", choices=[3072, 3073, 3074], type=int, required=True)
    p.add_argument("--mode", choices=["base", "scales", "curve", "drive"], required=True)
    p.add_argument("--panel", choices=["dev", "reserve"], default="dev")
    args = p.parse_args()
    fit = args.fit
    name = f"full_{fit}"
    cfg = read(OUT / "plan.json")["config"]
    assert read(OUT / "weights.json")["fits"][name] == file_digest(OUT / name / "model_8500.pt")
    assert cfg["actor"] == file_digest(Path(lane.__file__))
    dev = args.panel == "dev"
    evaluate(
        argparse.Namespace(
            name=name,
            out=f"curves/{args.panel}/{args.mode}/{name}",
            seed=10250000 if dev else 10500000,
            reps=6 if dev else 20,
            steps=8500,
            ahead=14.0 if args.mode != "drive" else 17.0,
            gain=1.18 if args.mode != "drive" else 1.30,
            mode=args.mode,
        )
    )
