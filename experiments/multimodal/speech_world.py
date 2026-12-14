"""Build matched visual interventions in the native TwoRoom simulator.

At a fixed point, hold the motor candidates and clip constant and move the
door to the other side of the straight line. Also repeat with the opposite
spoken direction at both doors. Only the evaluator sees the room parameters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .download import digest
from .robot_data import ensure, store

SEEDS = {"dev": 66493112, "test": 351772841}
COUNT = {"dev": 64, "test": 256}
TICKS = 8
DISTANCE = 40.0
RADIUS = 8.0
AXES = np.asarray([[1, 0], [-1, 0], [0, 1], [0, -1]], np.float32)
DEFAULT = Path("scratch/voice")


def programs():
    """Two curved paths for each of four possible motor endpoints."""
    weave = np.array([1, 1, 0, 0, 0, 0, -1, -1], np.float32)
    paths = []
    for axis in AXES:
        side = np.abs(axis[::-1])
        for sign in (-1, 1):
            paths.append(axis[None] + sign * weave[:, None] * side)
    curves = np.stack(paths)
    ensure(np.array_equal(curves[::2].sum(1), curves[1::2].sum(1)), "Command integral")
    return curves


def design(split):
    rng = np.random.default_rng(SEEDS[split])
    n = COUNT[split]
    cases = []
    for j in range(n):
        # Balance wall orientation and starting side exactly.
        axis = j % 2
        sign = (-1, 1)[(j // 2) % 2]
        q = 112 - sign * rng.integers(18, 23)
        along = int(rng.integers(45, 180))
        initial = np.asarray([q, along] if axis == 0 else [along, q], np.float32)
        gap = int(rng.integers(16, 21))
        perms = rng.permutation(8)
        seed = int(rng.integers(2**31 - 1))
        doors = along + gap * np.array([-1, 1])
        cases.append((axis, sign, initial, doors, seed, perms))
    return cases


def reset(env, axis, source, door, seed):
    # The dummy target is common to both commands and is never drawn.
    env.variation_space.set_init_value(
        {"wall.axis": 1 - axis, "door.position": np.array([door, 49, 49], dtype=np.int64)}
    )
    env.reset(
        seed=seed,
        options={"state": source.copy(), "target_state": np.array([30.0, 30.0], np.float32)},
    )
    ensure(
        env.wall_axis == 1 - axis
        and env.door_positions.tolist() == [door]
        and np.array_equal(env.agent_position.numpy(), source)
        and not env.render_target_flag,
        "TwoRoom reset mismatch",
    )


def collect(split):
    import cv2
    import torch
    from stable_worldmodel.envs.two_room.env import TwoRoomEnv

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    simulator = TwoRoomEnv(render_target=False)
    paths = programs()
    groups = []
    for j, (axis, sign, initial, doors, seed, perms) in enumerate(design(split)):
        programs_shuffled = paths[perms]
        images = []
        traces = []
        for door in doors:
            trajectories = []
            rgb = None
            for motors in programs_shuffled:
                reset(simulator, axis, initial, int(door), seed)
                frame = simulator.render()
                if rgb is not None:
                    ensure(np.array_equal(rgb, frame), "Initial image changed")
                rgb = frame
                sequence = []
                for request in motors:
                    _, _, _, _, info = simulator.step(request)
                    sequence.append(info["proprio"].copy())
                trajectories.append(np.stack(sequence))
            images.append(
                cv2.resize(
                    cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_AREA),
                    (64, 64),
                    interpolation=cv2.INTER_AREA,
                )
            )
            traces.append(np.stack(trajectories))
        trajectories = np.stack(traces)
        labels = 2 * axis + np.arange(2)
        goals = initial[None] + DISTANCE * AXES[labels]
        cross = AXES[labels, axis] == sign
        distances = np.linalg.norm(
            trajectories[:, None, :, -1, :] - goals[None, :, None, :], axis=-1
        )
        solved = distances < RADIUS
        # A blind tie between the two curves is sufficient in open space.
        # Crossing the wall requires different curves for the two doors.
        ensure(
            np.array_equal(solved.sum(-1), np.broadcast_to(2 - cross, (2, 2)))
            and not np.any(solved[0, cross] & solved[1, cross]),
            "Ambiguous benchmark",
        )
        ensure(not np.array_equal(images[0], images[1]), "Invisible change")
        groups.append(
            dict(
                images=np.stack(images),
                state=initial,
                plan=programs_shuffled,
                label=labels,
                cross=cross,
                goal=goals,
                trajectory=trajectories,
                hit=solved,
                doors=doors,
                seed=seed,
            )
        )
        if (j + 1) % 32 == 0:
            print(j + 1, "factorial groups", flush=True)
    simulator.close()
    return {k: np.stack([g[k] for g in groups]) for k in groups[0]}


def run(split, root):
    path = root / (split + ".npz")
    data = collect(split)
    store(path, **data)
    print(
        json.dumps(
            {
                "sha256": digest(path),
                "groups": len(data["images"]),
                "simulated_paths": len(data["images"]) * 16,
                "decisions": len(data["images"]) * 4,
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=SEEDS)
    p.add_argument("--root", type=Path, default=DEFAULT)
    run(**vars(p.parse_args()))
