"""RGB-only development probes for wall clearance on the completed corner panel.

Replace the ordinary planner's commands with zeros. This makes it possible
to look at just the escape behavior. We score only physical clearance here.
Archive the actions and simulator response for an exact physical replay.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.replication.design import COUNT, Body, Camera
from experiments.replication.rectify import Board, rectify
from experiments.transfer.records import require
from fiber.contour.outline import read
from fiber.contour.pose import PhaseSensor
from fiber.pro.model import initial, next_state
from fiber.pro.optics import Moments
from fiber.pro.search import error
from fiber.tempo.sweep import Sweep

from .corner_panel import PAIRS, verify
from .corner_set import clearance
from .corner_trial import CLEAR

ROOT = Path("results/tempo-gap")
HORIZON = 60
OPTIONS = {
    "clear": {},
    "nine": dict(target=9.0),
    "ten": dict(target=10.0),
    "eleven": dict(target=11.0),
    "twelve": dict(target=12.0),
    "faster": dict(target=9.65, speed=0.15),
    "slower": dict(target=9.65, speed=0.095),
    "pulse": dict(target=9.65, speed=0.18, rhythm=2),
    "pull": dict(pry=-0.105),
    "out": dict(pry=-0.19),
    "catch": dict(target=8.55, pry=-0.105),
    "press": dict(target=9.65, pry=-0.105),
    "far": dict(target=10.15, pry=-0.19),
    "lean": dict(target=9.65, fraction=0.12),
    "even": dict(target=9.65, prefer=0),
    "late": dict(target=9.65, prefer=-36),
}
HOT = (40, 1, 53, 44, 62, 2, 43, 59)
ORDER = HOT + tuple(i for i in range(PAIRS) if i not in HOT)


def build(n, device, values):
    kw = dict(CLEAR, **values)
    require(kw.pop("slide"), "Expected sweep")
    return Sweep(n, device, **kw)


def times(body, poses):
    event = clearance(body, poses) >= 30.0
    return np.where(event.any(-1), event.argmax(-1) + 1, -1)


def validate(data):
    require(list(data["tags"]) == list(OPTIONS), "Order")
    for k, width in (("actions", 2), ("pose", 3), ("pusher", 2), ("velocity", 2), ("phase", 1)):
        v = data[k]
        require(v.shape == (len(OPTIONS), COUNT, HORIZON, width) and np.isfinite(v).all(), k)
    require(data["phase"].dtype == np.uint8 and data["phase"].max() <= 4, "Sweep phase")
    require(np.abs(data["actions"]).max() <= 1.0, "Controls")
    require(not data["actions"][data["phase"][..., 0] == 0].any(), "No fallback motion")


@torch.no_grad()
def simulate(sim, eye, cases, kernel):
    p_goal, _, q_goal = sim.scene(cases[:, 1])
    images = eye.render(p_goal, q_goal)
    device = images.device
    board = Board(images)
    rgb = board(images)
    boxes = torch.as_tensor(read(rgb.cpu().numpy()), device=device)
    n = len(OPTIONS)
    rules = [build(COUNT, device, k) for k in OPTIONS.values()]
    sensor = PhaseSensor(Moments(device, trim=42), device)
    sensor.calibrate(rgb.repeat(n, 1, 1, 1), boxes.repeat(n, 1))
    goal = sensor(rgb.repeat(n, 1, 1, 1))
    grid = board.grid.repeat(n, 1, 1, 1)
    p, v, q = sim.scene(np.tile(cases[:, 0], (n, 1)))
    data = []
    x = None
    u = torch.zeros((len(p), 2), device=device)
    blank = torch.zeros_like(u[:COUNT])
    for _ in range(HORIZON):
        image = rectify(eye.render(p, q), grid)
        z = sensor(image)
        x = initial(z) if x is None else next_state(x, z, u)
        dist, yaw = error(z, goal)
        brake = (dist <= 8.25) & (yaw < 0.33)
        proposals = []
        for rule, state, target, stop in zip(
            rules, x.split(COUNT), goal.split(COUNT), brake.split(COUNT), strict=True
        ):
            cmd, _ = rule.command(state, target, boxes[:, 2:10], kernel, blank, stop)
            proposals.append(cmd)
        u = torch.cat(proposals)
        p, v, q = sim.step(p, v, q, u)
        phase = torch.cat([r.phase for r in rules])
        data.append(torch.cat((u, p, v, q, phase[:, None]), 1))
    values = torch.stack(data, 1).view(n, COUNT, HORIZON, -1).cpu().numpy()
    return dict(
        tags=np.array(list(OPTIONS)),
        actions=values[..., :2],
        pusher=values[..., 2:4],
        velocity=values[..., 4:6],
        pose=values[..., 6:9],
        phase=values[..., 9:].astype(np.uint8),
    )


def replay(sim, cases, data):
    p, v, q = sim.scene(np.tile(cases[:, 0], (len(OPTIONS), 1)))
    states = []
    u = torch.as_tensor(data["actions"], device=p.device).flatten(0, 1)
    for a in u.unbind(1):
        p, v, q = sim.step(p, v, q, a)
        states.append(torch.cat((p, v, q), 1))
    truth = np.concatenate([data[k] for k in ("pusher", "velocity", "pose")], -1)
    require(
        np.array_equal(torch.stack(states, 1).view(*truth.shape).cpu().numpy(), truth), "Replay"
    )


def run(directory, verify_only):
    from experiments.transfer.scene import Renderer, Simulator

    tic = time.monotonic()
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    specs, tasks = verify(weights=True)
    kernel = torch.load("models/aimed_0.pt", map_location="cpu", weights_only=True)["model"][
        "kernel"
    ].cuda()
    if not verify_only:
        directory.mkdir(parents=True, exist_ok=True)
    total = np.zeros((len(OPTIONS), 3), dtype=int)
    print("Controls", *OPTIONS, flush=True)
    for idx, j in enumerate(ORDER, 1):
        body = Body(**specs[j]["body"])
        sim = Simulator(body, COUNT * len(OPTIONS), "cuda")
        path = directory / f"trial{j:02d}.npz"
        if not path.exists():
            require(not verify_only, "Missing file")
            eye = Renderer(body, Camera(**specs[j]["camera"]), "cuda")
            data = simulate(sim, eye, tasks[j], kernel)
            validate(data)
            with path.with_suffix(".tmp").open("xb") as f:
                np.savez_compressed(f, **data)
            path.with_suffix(".tmp").rename(path)
        with np.load(path, allow_pickle=False) as f:
            data = dict(f)
        validate(data)
        replay(sim, tasks[j], data)
        t = times(body, data["pose"])
        counts = np.stack([((t > 0) & (t <= k)).sum(-1) for k in (25, 40, HORIZON)], -1)
        total += counts
        print(idx, j, counts[:, -1].tolist(), round(time.monotonic() - tic, 1), flush=True)
    print("Timing", total.tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--verify-only", action="store_true")
    run(**vars(parser.parse_args()))
