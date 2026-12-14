"""Fresh 16-way and nested 32-way simulated choices with goal images and curved commands."""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import harmonic_world as old
from . import speech_world as room
from .download import digest
from .robot_data import ensure, store

ROOT = old.ROOT.parent / "radial"
FILE = ROOT / "choices.npz"
COUNT = 128
SIZE = 32
SEED = 202612417


def headings():
    angle = np.arange(SIZE) * 2 * np.pi / SIZE
    v = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    v[np.abs(v) < 1e-10] = 0
    return v.astype(np.float32)


def programs():
    """One straight and two opposing bows with identical intended direction."""
    u = headings()
    side = np.column_stack((-u[:, 1], u[:, 0]))
    weave = np.asarray([1, 1, 1, 1, -1, -1, -1, -1], np.float32)
    q = weave[None, :, None] * side[:, None]
    x = np.repeat(u[:, None], 8, axis=1)
    return np.stack([x, 0.8 * x + 0.45 * q, 0.8 * x - 0.45 * q])


def cases():
    a, b = old.design()
    used = old.exclusions() | {tuple(d[2]) for d in a} | {tuple(d[1]) for d in b}
    g = np.random.default_rng(SEED)
    for i in range(COUNT):
        axis = i % 2
        sign = 1 - 2 * (i // 2 % 2)
        while True:
            along = int(g.integers(63, 162))
            pos = (112 + sign * 50, along)[:: 1 - 2 * axis]
            if pos not in used:
                break
        used.add(pos)
        yield (
            axis,
            np.array(pos, np.float32),
            along,
            int(g.integers(2**31 - 1)),
            g.permutation(SIZE),
        )


def observe():
    import cv2
    import torch
    from stable_worldmodel.envs.two_room.env import TwoRoomEnv

    from .goal_plans import frame

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    env = TwoRoomEnv(render_target=False)
    result = []
    for i, (axis, start, door, seed, perm) in enumerate(cases()):
        paths = programs()
        trace = []
        goals = []
        initial = None
        for j, p in enumerate(paths.reshape(-1, room.TICKS, 2)):
            room.reset(env, axis, start, door, seed)
            rgb = env.render()
            ensure(initial is None or np.array_equal(rgb, initial), "Different initial frames")
            initial = rgb
            trace.append(np.stack([env.step(u)[-1]["proprio"].copy() for u in p]))
            if j < SIZE:
                goals.append(env.render())
        rgb = frame(np.stack([initial, *goals]))
        result.append(
            dict(
                images=rgb[0],
                goal=rgb[1:],
                state=start,
                door=np.array(door),
                seed=np.array(seed),
                order=perm,
                trajectory=np.stack(trace).reshape(3, SIZE, room.TICKS, 2),
            )
        )
        if (i + 1) % 16 == 0:
            print(i + 1, "new initial positions", flush=True)
    env.close()
    return dict(plan=paths, **{k: np.stack([r[k] for r in result]) for k in result[0]})


def trials(data, n):
    """Return candidate order and hit masks. Keep exactly the common subset at 16."""
    ensure(n in (16, 32), "Choose 16 or 32 alternatives")
    scale = SIZE // n
    indices = data["order"]
    perm = indices[indices % scale == 0].reshape(len(indices), n)
    expected = data["state"][:, None, :] + 40 * headings()[::scale]
    final = data["trajectory"][np.arange(len(perm))[:, None], 0, perm, -1]
    near = np.linalg.norm(expected[:, :, None, :] - final[:, None, :, :], axis=-1) < (
        8 if n == 16 else 4
    )
    np.testing.assert_array_equal(near, np.arange(n)[None, :, None] == perm[:, None] // scale)
    return perm, near


def verify(data):
    np.testing.assert_array_equal(data["plan"], programs())
    np.testing.assert_array_equal(headings()[::2], old.old.headings())
    for j, (_, start, door, seed, order) in enumerate(cases()):
        np.testing.assert_array_equal(data["state"][j], start)
        np.testing.assert_array_equal(data["order"][j], order)
        ensure(data["seed"][j] == seed and data["door"][j] == door, "Modified layout")
    ensure(
        data["goal"].shape == (COUNT, SIZE, 64, 64, 3)
        and data["images"].shape == (COUNT, 64, 64, 3)
        and data["goal"].dtype == data["images"].dtype == np.uint8,
        "Wrong visual goals",
    )
    np.testing.assert_allclose(
        data["state"][:, None, None, None, :] + 5 * programs().cumsum(2),
        data["trajectory"],
        atol=1e-4,
        rtol=0,
    )
    np.testing.assert_allclose(
        data["trajectory"][:, 1, :, -1], data["trajectory"][:, 2, :, -1], atol=1e-4, rtol=0
    )
    ensure((data["goal"] != data["images"][:, None]).any((-1, -2, -3)).all(), "No visible change")
    for n in (16, 32):
        trials(data, n)


def read():
    log = json.loads(FILE.with_suffix(".json").read_text())
    ensure(
        log["file"] == digest(FILE) and log["code"] == digest(__file__) and log["passes"] == 2,
        "Different simulation",
    )
    with np.load(FILE, allow_pickle=False) as f:
        data = dict(f)
    verify(data)
    return data


def collect():
    from stable_worldmodel.envs.two_room import env

    result = observe()
    verify(result)
    repeat = observe()
    for k, x in result.items():
        np.testing.assert_array_equal(x, repeat[k])
    store(FILE, **result)
    record = dict(
        passes=2, file=digest(FILE), code=digest(__file__), environment=digest(env.__file__)
    )
    FILE.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    read()
    print(record)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    collect()
