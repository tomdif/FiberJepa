"""Evaluate frozen TwoRoom routes with six independent edits to their timing."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from fiberjepa import Predictor
from fiberjepa.steering import CHECKPOINT, DIRECTIONS, DURATIONS, Edit, route_scores, timed_commands

from . import speech_world as room
from .download import digest
from .modifier_data import LOCK, ROOT, WEIGHTS
from .robot_data import ensure

SEED = {"dev": 52140917, "test": 81731055}
COUNT = {"dev": 32, "test": 128}


def design(split):
    used = {tuple(point) for part in room.COUNT for _, _, point, *_ in room.design(part)}
    cases = []
    for key in SEED:
        rng = np.random.default_rng(SEED[key])
        cases = []
        for j in range(COUNT[key]):
            axis, sign = j % 2, (-1, 1)[(j // 2) % 2]
            while True:
                q = 112 - sign * int(rng.integers(18, 23))
                along = int(rng.integers(45, 180))
                initial = np.array((q, along) if axis == 0 else (along, q), np.float32)
                if tuple(initial) not in used:
                    break
            used.add(tuple(initial))
            gap = int(rng.integers(16, 21))
            seed = int(rng.integers(2**31 - 1))
            cases.append(
                (axis, sign, initial, along + gap * np.array([-1, 1]), seed, rng.permutation(8))
            )
        if key == split:
            return cases
    raise ValueError("Expected dev or test")


def camera(simulator, cases):
    import cv2

    pictures = []
    for axis, _, start, doors, seed, _ in cases:
        for door in doors:
            room.reset(simulator, axis, start, int(door), seed)
            rgb = cv2.resize(simulator.render(), (112, 112), interpolation=cv2.INTER_AREA)
            pictures.append(cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA))
    return np.stack(pictures).reshape(len(cases), 2, 64, 64, 3)


def select(p, cases, images):
    scores = []
    for first in range(0, len(cases), 16):
        group = cases[first : first + 16]
        ids = np.stack([2 * axis + np.arange(2) for axis, *_ in group])
        words = [DIRECTIONS[i] for i in ids.repeat(2, axis=0).ravel()]
        frames = images[first : first + 16].reshape(-1, 64, 64, 3).repeat(2, axis=0)
        points = np.stack([case[2] for case in group]).repeat(4, axis=0)
        perm = np.stack([case[-1] for case in group]).repeat(4, axis=0)
        z = route_scores(p, frames, points, words, permutations=perm).cpu().numpy()
        scores.append(z.reshape(len(group), 2, 2, 8))
    return np.concatenate(scores)


def choices(cases, scores):
    perm = np.stack([case[-1] for case in cases])
    ids = scores.argmax(-1)
    primary = perm[np.arange(len(perm))[:, None, None], ids]
    return np.stack((primary, primary[:, ::-1]), axis=1)


def targets(cases):
    initial = np.stack([case[2] for case in cases])
    direction = np.stack([2 * axis + np.arange(2) for axis, *_ in cases])
    labels = initial[:, None, :] + room.DISTANCE * room.AXES[direction]
    need = np.stack([room.AXES[d, a] == s for d, (a, s, *_) in zip(direction, cases, strict=True)])
    return labels, need


def execute(sim, cases, choice):
    # Axis order is group, camera condition, actual door, goal word, edit, time, xy.
    trajectories = np.empty((*choice.shape, 6, max(DURATIONS) + 1, 2), np.float32)
    bank = [[timed_commands(i, Edit.decode(k)) for k in range(6)] for i in range(8)]
    for j, (axis, _, start, doors, seed, _) in enumerate(cases):
        for d, door in enumerate(doors):
            done = {}
            for mode, w in np.ndindex(2, 2):
                route = int(choice[j, mode, d, w])
                target = trajectories[j, mode, d, w]
                if route in done:
                    target[:] = done[route]
                    continue
                for k, sequence in enumerate(bank[route]):
                    room.reset(sim, axis, start, int(door), seed)
                    target[k, 0] = start
                    for step, cmd in enumerate(sequence, 1):
                        _, _, stop, timeout, info = sim.step(cmd)
                        ensure(not (stop or timeout), "Reached the invisible dummy target")
                        target[k, step] = info["proprio"]
                    target[k, len(sequence) + 1 :] = target[k, len(sequence)]
                done[route] = target
        if (j + 1) % 16 == 0:
            print("simulated", j + 1, flush=True)
    return trajectories


def run(split, repeat):
    import cv2
    from stable_worldmodel.envs.two_room.env import TwoRoomEnv

    if split == "test" and not LOCK.is_file():
        raise ValueError("Freeze the procedure before scoring")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    path = ROOT / split / "rooms.npz"
    path.parent.mkdir(exist_ok=True, parents=True)
    sim = TwoRoomEnv(render_target=False)
    try:
        cases = design(split)
        images = camera(sim, cases)
        goals, cross = targets(cases)
        predictor = Predictor.from_checkpoint(WEIGHTS, sha256=CHECKPOINT)
        scores = select(predictor, cases, images)
        choice = choices(cases, scores)
        motions = execute(sim, cases, choice)
    finally:
        sim.close()
    print(
        "destination successes",
        (np.linalg.norm(motions[:, 0, :, :, :, -1] - goals[:, None, :, None], axis=-1) < 8).sum(
            (0, 1, 2)
        ),
    )
    data = dict(images=images, scores=scores, routes=choice, xy=motions, goals=goals, cross=cross)
    if repeat:
        with np.load(path, allow_pickle=False) as old:
            for key, x in data.items():
                ensure(np.array_equal(x, old[key]), "Replay changed " + key)
        return
    np.savez_compressed(path, **data)
    path.with_suffix(".json").write_text(
        json.dumps(
            dict(
                model=CHECKPOINT,
                seed=SEED[split],
                file=digest(path),
                split=split,
                count=COUNT[split],
                torch=str(torch.__version__),
                cv2=cv2.__version__,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=tuple(COUNT))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run(args.split, args.replay)
