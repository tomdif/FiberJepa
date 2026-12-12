"""A separate training intervention. Generate 20,000 RGB play episodes.

A reset samples a continuous two-part outline, distinct from the integer
test family. The simulator takes actions. The learner sees only measurements
of rendered RGB frames, their initial outline and the commands that were sent.
"""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from fiber.contour.outline import read
from fiber.pro.model import initial, local, next_state, rot
from fiber.pro.optics import Moments
from fiber.pro.search import circle, cross, unit

PLAY_SEED = 767834091
GROUPS = 200
TRAIN = 190
EPISODES = 100
LENGTH = 20


def outline(rng):
    from experiments.transfer.design import Body

    while True:
        w, h, v = rng.uniform([80, 24, 24], [132, 48, 68])
        d = (6300.0 - w * h) / v
        if 40 < d < 108:
            l = (w + v) / 2.0 - 14
            return Body(w, h, v, d, rng.uniform(-l, l))


def reset(rng, body, count):
    starts = []
    n = 0
    while n < count:
        obj = rng.uniform([10, 10, 0], [501, 501, 2 * np.pi], (count * 6, 3))
        ang = rng.uniform(0.0, 2 * np.pi, len(obj))
        length = rng.uniform(38.0, 170.0, (len(obj), 1))
        p = obj[:, :2] + np.stack([np.cos(ang), np.sin(ang)], 1) * length
        ok = body.valid_pose(obj) & body.valid_pusher(p, obj) & ((p >= 22) & (p <= 489)).all(1)
        x = np.column_stack([p, obj])[ok]
        starts.append(x)
        n += len(x)
    return np.concatenate(starts)[:count].astype(np.float32)


def commands(code, prev, noise, j):
    # Mix off-centre pursuit, smoothed commands and independent impulses.
    dist = code[:, 2:4] - code[:, :2]
    direction = unit(dist)
    r = noise[:, j]
    target = dist + cross(direction) * (r[:, 0:1] - 0.5) * 42.0
    drive = unit(target)
    bend = circle((r[:, 1:2] - 0.5) * 2.0)
    v = rot(drive, bend)
    v = v / v.abs().amax(1, keepdim=True).clamp_min(0.01)
    speed = (r[:, 2:3] * 1.25 + 0.1).clamp_max(1.0)
    carry = torch.where((r[:, 3:4] < 0.3) | (j == 0), 0.0, 0.76)
    u = carry * prev + (1.0 - carry) * v * speed
    u = torch.where(r[:, 4:5] < 0.08, 2.0 * r[:, 5:7] - 1.0, u)
    return (u + (r[:, 7:9] - 0.5) * 0.23).clamp(-1.0, 1.0)


def fingerprint(z, a, b):
    h = hashlib.sha256()
    for arr in [z, a, b]:
        h.update(np.ascontiguousarray(arr, dtype="<f4").tobytes())
    return h.hexdigest()


@torch.no_grad()
def produce(name, device="cuda", draw=PLAY_SEED, fixed=False, phase_lock=False):
    from experiments.transfer.design import BODIES, CAMERAS
    from experiments.transfer.scene import Renderer, Simulator
    from fiber.contour.pose import PhaseSensor

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    root = Path("data/contour") / name
    root.mkdir(exist_ok=False, parents=True)
    t = time.monotonic()
    rng = np.random.Generator(np.random.PCG64(draw))
    eyes = Moments(device, trim=42)
    tracker = PhaseSensor(eyes, device) if phase_lock else None
    meta = []
    for i in range(GROUPS):
        body = BODIES["tee"] if fixed else outline(rng)
        starts = reset(rng, body, EPISODES)
        noise = torch.as_tensor(rng.random((EPISODES, LENGTH, 9), dtype=np.float32), device=device)
        camera = CAMERAS["original"]
        sim = Simulator(body, EPISODES, device)
        eye = Renderer(body, camera, device)
        p, v, q = sim.scene(starts)
        im = eye.render(p, q)
        geometry = read(im.cpu().numpy())
        observed = torch.as_tensor(geometry, device=device)
        if tracker is not None:
            tracker.calibrate(im, observed)
        else:
            phase = local(observed[:, :2], eyes(im)[:, 4:6])
        z, a = [], []
        last = torch.zeros(EPISODES, 2, device=device)
        for j in range(LENGTH + 1):
            if tracker is not None:
                code = tracker(im)
            else:
                code = eyes(im)
                code = torch.cat([code[:, :4], rot(code[:, 4:6], phase)], 1)
            z.append(code)
            if j < LENGTH:
                last = commands(code, last, noise, j)
                a.append(last)
                p, v, q = sim.step(p, v, q, last)
                im = eye.render(p, q)
        code = torch.stack(z, 1).cpu().numpy()
        actions = torch.stack(a, 1).cpu().numpy()
        boxes = geometry[:, 2:10]
        path = root / f"group{i:03d}.npz"
        if not np.isfinite(code).all() or not np.isfinite(boxes).all():
            raise ValueError(path)
        np.savez_compressed(path, code=code, action=actions, boxes=boxes)
        meta.append(
            dict(
                index=i,
                body=asdict(body),
                split="train" if i < TRAIN else "validation",
                digest=fingerprint(code, actions, boxes),
            )
        )
        if (i + 1) % 10 == 0:
            print(i + 1, round(time.monotonic() - t, 1), flush=True)
    report = dict(draw=draw, groups=meta)
    if fixed or phase_lock:
        report.update(fixed=fixed, phase_lock=phase_lock)
    (root / "play.json").write_text(json.dumps(report, indent=2) + "\n")


def calibrate(flat, actions):
    """Use the same robust fit and free-space cutoffs, on training images only."""
    from fiber.anchor import fit_kernel

    stop = TRAIN * EPISODES * (LENGTH + 1)
    z = flat[:stop, :4].cpu().numpy()
    a = actions[:stop].cpu().numpy()
    step = np.arange(len(z)) % (LENGTH + 1)
    free = (np.abs(z[:, :2] - 111.5).max(1) < 80.0) & (
        np.linalg.norm(z[:, :2] - z[:, 2:4], axis=1) > 50.0
    )
    good = np.flatnonzero(free & (step >= 2) & (step < LENGTH))
    if len(good) < 100:
        raise ValueError("Insufficient free-space observations")
    kernel = fit_kernel(z[:, :2], a, good)
    print("free-space fit", len(good), kernel.round(4).tolist(), flush=True)
    return kernel


def pool(device, name):
    root = Path("data/contour") / name
    meta = (root / "play.json").read_bytes()
    groups = json.loads(meta)["groups"]
    if len(groups) != GROUPS:
        raise ValueError("Incomplete play corpus")
    all_obs = []
    all_u = []
    for i, item in enumerate(groups):
        with np.load(root / f"group{i:03d}.npz", allow_pickle=False) as f:
            z, u, boxes = f["code"], f["action"], f["boxes"]
        if (
            i != item["index"]
            or item["digest"] != fingerprint(z, u, boxes)
            or (i < TRAIN) != (item["split"] == "train")
            or z.shape != (EPISODES, LENGTH + 1, 6)
            or u.shape != (EPISODES, LENGTH, 2)
            or boxes.shape != (EPISODES, 8)
        ):
            raise ValueError("Training inputs changed")
        z = torch.as_tensor(z)
        u = torch.as_tensor(u)
        obs = initial(z)
        obs[:, 1:] = next_state(obs[:, :-1], z[:, 1:], u)
        obs[:, 2:, 8:10] = u[:, :-1]
        obs = torch.cat([obs, torch.as_tensor(boxes)[:, None].expand(-1, LENGTH + 1, -1)], -1)
        all_obs.append(obs)
        all_u.append(torch.nn.functional.pad(u, (0, 0, 0, 1)))
    flat = torch.cat(all_obs, 0).flatten(0, 1).to(device)
    actions = torch.cat(all_u, 0).flatten(0, 1).to(device)
    ids = torch.arange(len(flat), device=device)
    train = ids // (LENGTH + 1) < TRAIN * EPISODES
    mask = train & (ids % (LENGTH + 1) <= LENGTH - 6)
    valid = (~train) & (ids % (LENGTH + 1) == 0)
    move = flat[:, 12:14].norm(dim=1) + flat[:, 14].abs() * 16
    active = move.roll(-1) > 0.65
    hard = move.roll(-1) > 4.0
    wall = (flat[:, 2:4] - 111.5).abs().amax(-1) > 77.0
    return (
        flat,
        actions,
        ids[mask],
        ids[mask & active],
        ids[mask & (hard | wall)],
        ids[valid],
        hashlib.sha256(meta).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--draw", type=int, default=PLAY_SEED)
    p.add_argument("--phase-lock", action="store_true")
    p.add_argument("--fixed", action="store_true")
    produce(**vars(p.parse_args()))
