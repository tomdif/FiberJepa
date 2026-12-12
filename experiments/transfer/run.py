"""Register, run or replay the matched shape and camera study.

Run with python -m experiments.transfer.run from a Pro environment.
Use --root to keep new trial files separate from a downloaded release.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import warp as wp
from jepa_dojo.pusht_pro import warp_sim

from .design import (
    BODIES,
    CAMERAS,
    CHUNK,
    METHODS,
    PROPOSAL_RNG,
    SEEDS,
    STEPS,
    VIEWS,
    N,
    attainment,
    sample,
)
from .planners import Controller
from .records import (
    HEADER,
    LOCK,
    PANEL,
    RAW,
    digest,
    inputs,
    key,
    load_cases,
    pose_errors,
    read,
    require,
    sha,
    write,
)
from .scene import Renderer, Simulator


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_sources():
    frozen = inputs()
    require(frozen["design"]["n"] % CHUNK == 0, "Unmatched solver batch")
    upstream = frozen["pro"]["upstream"]
    base = Path(warp_sim.__file__).parent
    for path in ("sim.py", "warp_sim.py", "render.py", "render_fast.py"):
        require(sha(base / path) == upstream[path], f"Simulator mismatch at {path}")
    for model in frozen["pro"]["models"]:
        require(sha(model["path"]) == model["sha"], "Checkpoint changed")
    require(wp.__version__ == "1.19.0", "Warp version")
    return frozen


def lock():
    require(not LOCK.exists() and not RAW.exists(), "Use a new, unscored output directory")
    cases = sample()
    if not PANEL.exists():
        with PANEL.open("x", newline="") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(HEADER.split(","))
            for idx, row in enumerate(cases.reshape(N, -1)):
                out.writerow([idx, *[format(float(x), ".9g") for x in row]])
    require(np.array_equal(cases, load_cases()), "Task serialization failed")
    frozen = verify_sources()
    write(LOCK, {"utc": now(), **frozen})
    print(f"Registered {sha(LOCK)}")


def runtime():
    return dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        warp=wp.__version__,
        numpy=np.__version__,
        precision=torch.get_float32_matmul_precision(),
    )


def rng_digest():
    return digest(torch.cuda.get_rng_state())


def array(t):
    return t.detach().cpu().numpy()


def simulate(sim, canvas, policy, cases):
    pos, vel, pose = sim.scene(cases[:, 0])
    pg, _, qg = sim.scene(cases[:, 1])
    goal = canvas.render(pg, qg)
    torch.manual_seed(PROPOSAL_RNG)
    policy.reset(goal)
    identity = {"goal": digest(goal), "rng_before": rng_digest()}
    rows = []
    for step in range(STEPS):
        rgb = canvas.render(pos, pose)
        if step == 0:
            identity["start"] = digest(rgb)
        u = policy.act(rgb)
        pos, vel, pose = sim.step(pos, vel, pose, u)
        rows.append(
            torch.cat(
                (
                    u,
                    pos,
                    vel,
                    pose,
                    policy.xyz[:, :6],
                    policy.last_cost[:, None],
                    policy.braking[:, None].float(),
                ),
                dim=1,
            )
        )
    identity["rng_after"] = rng_digest()
    recorded = array(torch.stack(rows, 1))
    require(np.isfinite(recorded).all(), "Nonfinite observation, command or cost")
    require(np.abs(recorded[..., :2]).max() <= 1.0, "Unbounded command")
    return identity, dict(
        actions=recorded[..., :2],
        pusher=recorded[..., 2:4],
        velocity=recorded[..., 4:6],
        pose=recorded[..., 6:9],
        observation=recorded[..., 9:15],
        cost=recorded[..., 15],
        brake=recorded[..., 16].astype(bool),
        goal=array(policy.goal),
    )


def replay(sim, cases, record):
    """The sole inputs to physics at replay are the registered starts and logged commands."""
    p, v, q = sim.scene(cases[:, 0])
    actions = torch.as_tensor(record["actions"], device=sim.tdev)
    states = []
    for step in range(STEPS):
        p, v, q = sim.step(p, v, q, actions[:, step])
        states.append(torch.cat([p, v, q], 1))
    observed = array(torch.stack(states, 1))
    truth = np.concatenate([record["pusher"], record["velocity"], record["pose"]], axis=2)
    require(np.array_equal(observed, truth), "Contact replay differs from logged state")


def grade(cases, shape, record):
    distance, yaw = pose_errors(cases, shape, record["pose"])
    entry, hit = attainment(distance, yaw)
    return dict(first=entry.tolist(), hold=hit.tolist(), solved=int((hit > 0).sum()))


def read_verified(folder, condition, cases):
    data = read(folder / "receipt.json")
    require(data["key"] == key(*condition) and data["registry"] == sha(LOCK), "Wrong cell or lock")
    file = folder / "trajectory.npz"
    require(sha(file) == data["trajectory"], "Trial checksum")
    with np.load(file, allow_pickle=False) as raw:
        record = dict(raw)
    require(grade(cases, condition[2], record) == data["outcome"], "Grade changed")
    require(data["replay"] is True, "Missing replay")
    return data, record


@torch.no_grad()
def study(root, device, mode, seeds):
    register = read(LOCK)
    register.pop("utc")
    require(register == verify_sources(), "Different lock, data or code")
    cases = load_cases()
    root.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    for seed in seeds:
        for method in METHODS:
            controller = None
            for name, body in BODIES.items():
                sim = Simulator(body, N, device)
                for view in VIEWS:
                    condition = (seed, method, name, view)
                    tag = key(*condition)
                    folder = root / tag
                    if folder.exists() or mode == "replay":
                        data, out = read_verified(folder, condition, cases)
                        if mode == "replay":
                            replay(sim, cases, out)
                            print("Replayed", tag, flush=True)
                        continue
                    if controller is None:
                        controller = Controller(N, device, f"models/pro_{seed}.pt", method)
                    camera = Renderer(body, CAMERAS[view], device)
                    begin = now()
                    identity, out = simulate(sim, camera, controller, cases)
                    if method != "fiber" or seed != seeds[0]:
                        first = root / key(seeds[0], "fiber", name, view) / "receipt.json"
                        require(
                            identity == read(first)["identity"], "RGB or random stream mismatch"
                        )
                    replay(sim, cases, out)
                    gradebook = grade(cases, name, out)
                    with TemporaryDirectory(dir=root) as tmp:
                        staging = Path(tmp)
                        file = staging / "trajectory.npz"
                        np.savez_compressed(file, **out)
                        write(
                            staging / "receipt.json",
                            dict(
                                key=tag,
                                registry=sha(LOCK),
                                trajectory=sha(file),
                                identity=identity,
                                begin=begin,
                                finish=now(),
                                runtime=runtime(),
                                replay=True,
                                outcome=gradebook,
                            ),
                        )
                        os.rename(staging, folder)
                    print(
                        "Recorded and replayed",
                        tag,
                        "seconds",
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
            del controller
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["lock", "run", "replay"])
    p.add_argument("--root", type=Path, default=RAW)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    args = p.parse_args()
    if not __debug__:
        raise SystemExit("Keep model assertions enabled")
    if args.command == "lock":
        lock()
    else:
        study(args.root, torch.device("cuda"), args.command, args.seeds)
