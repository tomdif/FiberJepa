"""Training-only interventions with random, equal-integral paths in TwoRoom.

This generator does not read evaluation scenes or speech files. Each block
varies two factors independently: the visual environment and the command
order. Save every outcome, including collisions and uninformative groups.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .download import digest
from .robot_data import ensure, store

SEED = 71822693
GROUPS = 16384


def sample(i):
    """Generate two rooms and two continuous-control programs.

    Start at subpixel locations away from the occupied wall. Bias sampling
    towards nearby obstacles. Use a randomly accelerated path and its time
    reversal, rounding to a dyadic grid so every sum is exact in float32.
    """
    r = np.random.default_rng([SEED, i])
    axis = int(r.integers(2))
    sign = r.choice([-1, 1])
    initial = np.empty(2, np.float32)
    initial[axis] = 112.0 - sign * r.uniform(13.1, 40.5)
    initial[1 - axis] = r.uniform(48, 176)
    # Subpixel lattice disjoint from the integer starts used for evaluation.
    initial = np.floor(4 * initial) / 4 + np.float32(0.125)
    offsets = r.uniform(0, 36, 2) * r.permutation([-1, 1])
    doors = np.rint(initial[1 - axis] + offsets).clip(9, 214).astype(int)
    drive = np.empty(2)
    drive[axis] = sign * r.uniform(0.52, 1.42) if r.random() < 0.83 else r.uniform(-1, 1)
    drive[1 - axis] = r.uniform(-0.74, 0.74)
    curve = r.normal(0, 0.32, (8, 2))
    t = np.pi * (np.arange(8) + 0.5) / 8
    for k in (1, 2, 3):
        bend = r.normal(0, [0.42, 0.42])
        bend[1 - axis] += r.choice([-1, 1]) * r.uniform(0.1, 1.65)
        curve += np.cos(k * t)[:, None] * bend / k
    u = np.rint(np.clip(curve + drive, -1, 1) * 128).astype(np.float32) / 128
    # At least one nonintegral command, and distinguishable alternatives.
    u[0, 1 - axis] = np.clip(u[0, 1 - axis], -0.9921875, 0.9921875)
    if u[0, 1 - axis] == 0 or u[0, 1 - axis] == u[-1, 1 - axis]:
        u[0, 1 - axis] = 0.0078125 if u[-1, 1 - axis] != 0.0078125 else -0.0078125
    return axis, initial, doors, np.stack([u, u[::-1]]), int(r.integers(2**31 - 1))


def init():
    import cv2
    import torch
    from stable_worldmodel.envs.two_room.env import TwoRoomEnv

    global simulator
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    simulator = TwoRoomEnv(render_target=False)


def frame():
    import cv2

    x = cv2.resize(simulator.render(), (112, 112), interpolation=cv2.INTER_AREA)
    return cv2.resize(x, (64, 64), interpolation=cv2.INTER_AREA)


def rollout(i):
    axis, start, doors, paths, seed = sample(i)
    images, states, future = [], [], []
    for door in doors:
        simulator.variation_space.set_init_value(
            {
                "wall.axis": 1 - axis,
                "door.position": np.array([door, 49, 49], np.int64),
            }
        )
        row, targets = [], []
        for path in paths:
            simulator.reset(
                seed=seed,
                options={
                    "state": start.copy(),
                    "target_state": np.asarray([30.0, 30.0], np.float32),
                },
            )
            ensure(
                simulator.wall_axis == 1 - axis
                and simulator.door_positions.tolist() == [door]
                and np.array_equal(simulator.agent_position.numpy(), start)
                and not simulator.render_target_flag,
                "Unexpected initial condition",
            )
            if not row:
                images.append(frame())
            observed = []
            for u in path:
                info = simulator.step(u)[-1]
                observed.append(info["proprio"].copy())
            row.append(np.stack(observed))
            targets.append(frame())
        states.append(np.stack(row))
        future.append(np.stack(targets))
    return dict(
        state=start,
        rgb=np.stack(images),
        action=paths,
        trajectory=np.stack(states),
        target=np.stack(future),
    )


def run(workers, root, groups):
    path = root / "explore" / "train.npz"
    data = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=init) as pool:
        for i, item in enumerate(pool.map(rollout, range(groups), chunksize=32)):
            if not data:
                data = {k: np.empty((groups, *v.shape), v.dtype) for k, v in item.items()}
            for k, v in item.items():
                data[k][i] = v
            if (i + 1) % 512 == 0 or i + 1 == groups:
                print(i + 1, "groups", flush=True)
    last = data["trajectory"][:, :, :, -1]
    order = np.linalg.norm(last[:, :, 1] - last[:, :, 0], axis=-1)
    room = np.linalg.norm(last[:, 1] - last[:, 0], axis=-1)
    ensure(
        np.array_equal(data["action"][:, 0].sum(1), data["action"][:, 1].sum(1)),
        "Unequal integrals",
    )
    store(path, **data)
    meta = dict(
        seed=SEED,
        groups=groups,
        windows=4 * groups,
        sha256=digest(path),
        order_pairs_over_5px=int((order > 5).sum()),
        scene_pairs_over_5px=int((room > 5).sum()),
    )
    print(meta, flush=True)
    (path.parent / "index.json").write_text(json.dumps({"train": meta}, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--root", type=Path, default=Path("scratch/joint"))
    p.add_argument("--groups", type=int, default=GROUPS)
    run(**vars(p.parse_args()))
