"""Preregistered replication using only the original OGBench medium stitch dataset.
The visual code, lane estimation, predictor, gains and budget are kept fixed.
No offline interactions, start images or goals come from the alternate H-JEPA archive.
"""

import argparse
import fcntl
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_ant_lane as lane
from . import omni_v12_ant_stride as stride
from .omni_v12_ant_lane import ENV_NAME, Route, Walker
from .omni_v12_ant_rhythm import Vision
from .omni_v12_ant_stride import Stride, encode_ground, loss
from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import atomic_save
from .omni_v12_cycle import read, stamp
from .omni_v12_ogbench_cache import CACHE as RGB
from .omni_v12_ogbench_cache import OUT, PIN


def subset(n, spec, device):
    # Replay from raw actions. rgb5[t] corresponds to global row 5*t.
    lens = np.load(RGB / "ep_len.npy", "r")[:n]
    assert np.all(lens == 201) and n % 5 == 0
    n_steps = int(lens.sum())
    rgb = np.load(RGB / "rgb5.npy", "r")[: n_steps // 5]
    actions = np.load(RGB / "action.npy", "r")[:n_steps]
    assert np.isfinite(actions).all(1).sum() == n_steps - n
    prev = torch.from_numpy(np.array(actions)).to(device)
    z = torch.empty(len(rgb), 2, device=device)
    crop = torch.empty((len(rgb), 32, 32, 3), dtype=torch.uint8, device=device)
    for j in range(0, len(z), 1024):
        part = torch.from_numpy(rgb[j : j + 1024].copy()).to(device)
        z[j : j + len(part)] = encode_ground(part, spec)
        crop[j : j + len(part)] = part[:, 16:48, 16:48]
    # Require two complete history chunks and room for all goals. Discard
    # any frames missing an unambiguous floor signal, without using state.
    rows = torch.arange(len(z), device=device)
    step = (rows * 5) % 201
    i = rows[(step >= 10) & (step <= 170)]
    valid = torch.isfinite(z[i[:, None] + torch.arange(-2, 7, device=device)]).all(2).all(1)
    print("rows", len(i), "usable", int(valid.sum()), flush=True)
    return crop, z, prev, i[valid]


def train(a):
    torch.manual_seed(a.seed)
    spec = read(OUT / "dataset.json")["encoder"]
    out = OUT / a.name
    out.mkdir(exist_ok=True, parents=True)
    model = Stride().cuda().to(memory_format=torch.channels_last)
    cfg = dict(
        args=vars(a),
        source=file_digest(Path(stride.__file__)),
        loader=file_digest(Path(__file__)),
        archive=file_digest(OUT / "dataset.json"),
        spec=spec,
        n=sum(p.numel() for p in model.parameters()),
        observations="rgb5.npy, action.npy, ep_len.npy only",
    )
    if (out / "plan.json").exists():
        assert read(out / "plan.json") == cfg
    if (out / "done.json").exists():
        return
    save_json(out / "plan.json", cfg)
    print(cfg, flush=True)
    data = subset(a.episodes, spec, "cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.01, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, 0.00008)
    for k in range(1, a.steps + 1):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            inv, pos, latent, ce = loss(model, data, a.batch)
            total = inv + a.w * (0.5 * pos + 0.2 * latent + 0.06 * ce)
        if k % 200 == 0:
            print(
                k,
                "inverse, motion, cosine error, contrast",
                np.round([float(x.detach()) for x in [inv, pos, latent, ce]], 4),
                flush=True,
            )
            assert torch.isfinite(total)
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        if k in (2000, a.steps):
            path = out / f"model_{k}.pt"
            atomic_save(path, dict(state=model.state_dict(), spec=cfg))
            save_json(out / f"weights_{k}.json", dict(sha=file_digest(path)))
    save_json(out / "done.json", dict(step=a.steps, sha=file_digest(path)))


def evaluate(a):
    import ogbench

    torch.set_num_threads(1)
    p = OUT
    video = RGB / "video.npz"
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
        graph=file_digest(Path(lane.__file__)),
        archive=file_digest(OUT / "dataset.json"),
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


def plan():
    return dict(
        data=file_digest(OUT / "dataset.json"),
        sha=PIN,
        loader=file_digest(Path(__file__)),
        trainer=file_digest(Path(stride.__file__)),
        actor=file_digest(Path(lane.__file__)),
        seeds=[3072, 3073, 3074],
        w=1.0,
        steps=8500,
        episodes=5000,
        batch=384,
        assessment="All five native RGB goals. Average success in 1000 commands on 20 starts each, all three fits. No goal coordinates, simulator pose or proprioception.",
        resets=9470000,
        reps=20,
        ahead=14.0,
        gain=1.18,
    )


def main():
    config = plan()
    lock = OUT / "plan.json"
    manifest = read(OUT / "dataset.json")
    assert manifest["sha256"] == PIN
    for filename, digest in manifest["cache"].items():
        assert file_digest(RGB / filename) == digest
    guard = (OUT / ".train.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not lock.exists():
        save_json(lock, dict(when=stamp(), config=config))
    assert read(lock)["config"] == config
    weights = {}
    for seed in config["seeds"]:
        name = f"full_{seed}"
        assert plan() == config
        print(stamp(), name, flush=True)
        train(argparse.Namespace(name=name, seed=seed, w=1.0, episodes=5000, steps=8500, batch=384))
        weights[name] = file_digest(OUT / name / "model_8500.pt")
        assert read(OUT / name / "done.json")["sha"] == weights[name]
    path = OUT / "weights.json"
    if not path.exists():
        save_json(path, dict(when=stamp(), plan=file_digest(lock), fits=weights))
    assert read(path)["fits"] == weights
    pending = []
    for name in weights:
        with (OUT / (name + ".log")).open("a") as log:
            pending.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "experiments.multimodal.omni_v12_ogbench_lane",
                        "--evaluate",
                        name,
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
    codes = [job.wait() for job in pending]
    if any(codes):
        raise RuntimeError(codes)
    print(stamp(), "Finished original dataset test", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evaluate", type=str, default="")
    args = p.parse_args()
    if args.evaluate:
        c = plan()
        assert c == read(OUT / "plan.json")["config"]
        assert (
            file_digest(OUT / args.evaluate / "model_8500.pt")
            == read(OUT / "weights.json")["fits"][args.evaluate]
        )
        evaluate(
            argparse.Namespace(
                name=args.evaluate,
                out=args.evaluate + "/evaluation",
                seed=c["resets"],
                reps=c["reps"],
                steps=c["steps"],
                ahead=c["ahead"],
                gain=c["gain"],
            )
        )
    else:
        main()
