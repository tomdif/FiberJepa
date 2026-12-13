"""Verify the model registry, run the fixed comparison and replay every trajectory."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from experiments.contour.design import DEV
from experiments.contour.run import check, episode
from experiments.contour.run import controller as earlier
from experiments.replication.design import COUNT, generate
from experiments.replication.run import Inputs, score
from experiments.transfer.design import SEEDS, STEPS, Body, Camera
from experiments.transfer.records import read, require, sha, write
from experiments.transfer.run import now, replay, rng_digest, runtime
from experiments.transfer.scene import Renderer, Simulator
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import Extend

from .design import ARMS, CAPS, EXTRA, GROUPS, LOCK, OPTIONS, TRACES, label, load
from .registry import verify
from .statistics import grade


def register():
    require(not TRACES.exists() and not LOCK.exists(), "Already started")
    load()
    frozen = verify(deep=True)
    write(LOCK, dict(utc=now(), **frozen))
    print("Registered", sha(LOCK), flush=True)


def policy(arm, seed, device):
    if arm in ("legacy", "contour"):
        return earlier(arm, seed, device)
    if arm in EXTRA:
        base, keep, corner = EXTRA[arm]
        return Extend(policy(base, seed, device), prefix=keep, corner=corner, final=CAPS[-1])
    return TempoPolicy(COUNT, device, seed=seed, rectify=False, **OPTIONS[arm])


def replay_long(sim, cases, record):
    p, v, q = sim.scene(cases[:, 0])
    device = sim.tdev
    actions = torch.as_tensor(record["actions"], device=device)
    require(actions.shape == (len(cases), CAPS[-1], 2), "Action count")
    history = []
    for u in actions.unbind(1):
        p, v, q = sim.step(p, v, q, u)
        history.append(torch.cat([p, v, q], 1))
    states = torch.stack(history, 1).cpu().numpy()
    logged = np.concatenate([record[k] for k in ("pusher", "velocity", "pose")], 2)
    require(np.array_equal(states, logged), "Continuation did not replay")


def continuation(model, sim, eye, cases, rng):
    # Rerun the controller from the original start. No simulator state,
    # observations or predictions are copied from a shorter trial.
    pg, _, qg = sim.scene(cases[:, 1])
    p, v, q = sim.scene(cases[:, 0])
    agent = Inputs(model, "rectified", rng)
    agent.reset(eye.render(pg, qg))
    frames = []
    before = rng_digest()
    for t in range(CAPS[-1]):
        u = agent.act(eye.render(p, q))
        p, v, q = sim.step(p, v, q, u)
        frames.append(
            torch.cat(
                [u, p, v, q, agent.xyz[:, :6], agent.braking[:, None], agent.override[:, None]], 1
            )
        )
        if t + 1 == STEPS:
            strict = rng_digest()
    history = torch.stack(frames, 1).cpu().numpy()
    require(np.isfinite(history).all() and np.abs(history[..., :2]).max() <= 1, "Invalid control")
    record = dict(
        actions=history[..., :2],
        pusher=history[..., 2:4],
        velocity=history[..., 4:6],
        pose=history[..., 6:9],
        observation=history[..., 9:15],
        brake=history[..., 15].astype(bool),
        override=history[..., 16].astype(bool),
        goal=model.goal.cpu().numpy(),
        geometry=model.geometry.cpu().numpy(),
    )
    random = dict(rng_before=before, rng_after=strict, rng_end=rng_digest())
    processed = agent.collect(record)
    replay_long(sim, cases, record)
    return random, processed, record


def outcome(arm, cases, body, record):
    if arm in ARMS:
        return score(cases, body, record)
    e, h = grade(cases, body, record["pose"])
    return dict(first=e.tolist(), hold=h.tolist(), solved=int((h > 0).sum()))


def check_prefix(arm, row, data, base, old):
    _, keep, corner = EXTRA[arm]
    for k in ("actions", "pusher", "velocity", "pose", "observation", "brake"):
        require(np.array_equal(data[k][:, :keep], old[k][:, :keep]), "Different prefix " + k)
    for k in ("goal", "matrix", "geometry", "estimated"):
        require(np.array_equal(data[k], old[k]), "Different goal " + k)
    for k in ("rng_before", "rng_after"):
        require(row["raw"][k] == base["raw"][k], "Different random stream")
    require(row["processed"] == base["processed"], "Different image transform")
    require(not data["override"][:, :keep].any(), "Early activation")
    require(corner or not data["override"].any(), "Undeclared contact rule")


def verified(folder, registry, arm, body, cases):
    path = folder / "trajectory.npz"
    row = read(folder / "receipt.json")
    require(row["registry"] == registry and row["key"] == folder.name, "Invalid receipt")
    require(row["trajectory"] == sha(path) and row["replay"] is True, "Recheck file")
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    require(outcome(arm, cases, body, data) == row["outcome"], "Regrade")
    return row, data


def save(root, tag, registry, arm, model, sim, eye, cases, rng):
    start = now()
    record = episode if arm in ARMS else continuation
    raw, processed, trace = record(model, sim, eye, cases, rng)
    with TemporaryDirectory(dir=root) as folder:
        file = Path(folder) / "trajectory.npz"
        np.savez_compressed(file, **trace)
        row = dict(
            key=tag,
            registry=registry,
            trajectory=sha(file),
            begin=start,
            finish=now(),
            raw=raw,
            processed=processed,
            replay=True,
            runtime=dict(**runtime(), opencv=cv2.__version__),
            outcome=outcome(arm, cases, sim.body, trace),
        )
        write(Path(folder) / "receipt.json", row)
        os.rename(folder, root / tag)
    return row, trace


@torch.no_grad()
def study(command, device, root=TRACES):
    frozen = read(LOCK)
    frozen.pop("utc")
    require(frozen == verify(), "Model, design or program changed since lock")
    registry = sha(LOCK)
    spec, table = load()
    start = time.monotonic()
    if command == "run":
        root.mkdir(exist_ok=True, parents=True)
    shared = {}
    end_stream = {}
    for seed in SEEDS:
        for arm in (*ARMS, *EXTRA):
            model = None
            for j, (s, cases) in enumerate(zip(spec, table, strict=True)):
                tag = label(j, arm, seed)
                folder = root / tag
                body = Body(**s["body"])
                if folder.exists() or command == "replay":
                    row, data = verified(folder, registry, arm, body, cases)
                    if command == "replay":
                        check_sim = replay if arm in ARMS else replay_long
                        check_sim(Simulator(body, COUNT, device), cases, data)
                else:
                    if model is None:
                        model = policy(arm, seed, device)
                    sim = Simulator(body, COUNT, device)
                    eye = Renderer(body, Camera(**s["camera"]), device)
                    row, data = save(root, tag, registry, arm, model, sim, eye, cases, s["rng"])
                if arm in ARMS:
                    check(shared, j, row, data)
                else:
                    name = EXTRA[arm][0]
                    first = root / label(j, name, seed)
                    base, old = verified(first, registry, name, body, cases)
                    check_prefix(arm, row, data, base, old)
                    stream = row["raw"]["rng_end"]
                    require(
                        end_stream.setdefault(j, stream) == stream, "Continuation stream mismatch"
                    )
                if (j + 1) % 10 == 0 or j == 0:
                    print(command, tag, round(time.monotonic() - start, 2), flush=True)
            del model
            torch.cuda.empty_cache()
    require(len(shared) == 6 * GROUPS and len(end_stream) == GROUPS, "Panel incomplete")
    expected = {label(j, a, s) for j in range(GROUPS) for a in (*ARMS, *EXTRA) for s in SEEDS}
    require(expected == {p.name for p in root.iterdir() if p.is_dir()}, "Unexpected subdirectory")


@torch.no_grad()
def smoke():
    # Never touch the registered challenge panel here.
    device = torch.device("cuda")
    settings, table = generate(*DEV[0])
    s = settings[0]
    cases = table[0]
    body = Body(**s["body"])
    sim = Simulator(body, COUNT, device)
    eye = Renderer(body, Camera(**s["camera"]), device)
    shared = {}
    cache = {}
    for arm in (*ARMS, *EXTRA):
        agent = policy(arm, SEEDS[0], device)
        record = episode if arm in ARMS else continuation
        raw, processed, trace = record(agent, sim, eye, cases, s["rng"])
        row = dict(raw=raw, processed=processed)
        if arm in ARMS:
            check(shared, 0, row, trace)
            cache[arm] = (row, trace)
        else:
            check_prefix(arm, row, trace, *cache[EXTRA[arm][0]])
        print("Engineering execution and replay", arm, flush=True)
        del agent
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["smoke", "lock", "run", "replay"])
    p.add_argument("--root", type=Path, default=TRACES)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.command == "lock":
        register()
    elif args.command == "smoke":
        smoke()
    else:
        study(args.command, torch.device("cuda"), args.root)
