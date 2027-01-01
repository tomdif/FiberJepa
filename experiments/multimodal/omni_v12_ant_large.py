"""Apply frozen medium OGBench fits to large stitch using visual map transfer."""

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
        graph = Route(data["z"])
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
    fit = p.parse_args().fit
    name = f"full_{fit}"
    cfg = read(OUT / "plan.json")["config"]
    assert read(OUT / "weights.json")["fits"][name] == file_digest(OUT / name / "model_8500.pt")
    assert cfg["actor"] == file_digest(Path(lane.__file__))
    evaluate(
        argparse.Namespace(
            name=name, out=name + "/evaluation", seed=9970000, reps=20, steps=8500, ahead=14.0, gain=1.18
        )
    )
