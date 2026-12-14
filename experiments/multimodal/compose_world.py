"""Independent two-cue movement requests with eight commands and no candidate paths."""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import radial_world as earlier
from .download import digest
from .robot_data import ensure, store

ROOT = earlier.ROOT.parent / "composition"
BANK = ROOT / "scenes.npz"
SIZE = 3486
LENGTH = 8
UNIT = 40.0
OFFSET = 0.33
MAX_SPEED = 0.78
TOLERANCE = 4.0
SEED = 4811972
SHIFTS = ("original", "bgr", "mono", "negative")


def design(seed=SEED):
    """All scene and demonstration choices are independent of the recording labels."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(SIZE)
    axis = (np.arange(SIZE) % 2)[order]
    side = 1 - 2 * ((np.arange(SIZE) // 2) % 2)[order]
    along = rng.uniform(56, 167, SIZE)
    across = 112 + side * rng.uniform(45, 56, SIZE)
    position = np.column_stack(
        [np.where(axis == 0, across, along), np.where(axis == 0, along, across)]
    ).astype(np.float32)
    theta = rng.uniform(-np.pi, np.pi, SIZE)
    magnitude = rng.uniform(0.24, 0.44, SIZE)
    request = np.column_stack([np.cos(theta), np.sin(theta)]) * magnitude[:, None]
    perp = np.column_stack([-np.sin(theta), np.cos(theta)])
    bow = rng.uniform(-0.28, 0.28, SIZE)[:, None] * perp
    sign = np.repeat([1, -1], 4)
    commands = request[:, None, :] + bow[:, None, :] * sign[None, :, None]
    key = rng.integers(2**31, size=SIZE)
    perm = rng.permutation(SIZE)
    ensure(
        len(np.unique(position, axis=0)) == SIZE and len(np.unique(key)) == SIZE,
        "Repeated key or position",
    )
    ensure(np.all(np.linalg.norm(commands, axis=-1) < 1), "Candidate saturation")
    return dict(
        axis=axis,
        door=np.rint(along).astype(int),
        start=position,
        commands=commands.astype(np.float32),
        seed=key,
        permutation=perm,
    )


def environment():
    import cv2
    import torch
    from stable_worldmodel.envs.two_room.env import TwoRoomEnv

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    return TwoRoomEnv(render_target=False)


def reset(env, d, i):
    axis = int(d["axis"][i])
    position = d["start"][i]
    door = int(d["door"][i])
    env.variation_space.set_init_value(
        {"wall.axis": 1 - axis, "door.position": np.array([door, 49, 49], dtype=np.int64)}
    )
    # The simulator's own target is invisible and far outside the experiment.
    target = np.where(position < 112, 188.0, 36.0).astype(np.float32)
    env.reset(seed=int(d["seed"][i]), options=dict(state=position.copy(), target_state=target))


def transform(x, mode):
    if mode == "original":
        return x
    if mode == "bgr":
        return np.ascontiguousarray(x[..., ::-1])
    if mode == "mono":
        return np.rint(x.mean(-1, keepdims=True)).astype(np.uint8).repeat(3, -1)
    if mode == "negative":
        return 255 - x
    raise ValueError(mode)


def observe(d, env):
    from .goal_plans import frame

    pairs = []
    labels = []
    for i in range(SIZE):
        reset(env, d, i)
        start = env.render()
        trace = []
        for u in d["commands"][i]:
            _, _, done, trunc, info = env.step(u)
            ensure(not (done or trunc), "Early end")
            trace.append(info["proprio"].copy())
        labels.append(np.stack(trace))
        pairs.append(frame(np.stack([start, env.render()])))
        if (i + 1) % 500 == 0:
            print(i + 1, flush=True)
    return dict(images=np.stack(pairs), trajectory=np.stack(labels))


def verify(d):
    ref = design()
    for k, v in ref.items():
        np.testing.assert_array_equal(d[k], v)
    expected = d["start"][:, None] + d["commands"].cumsum(1) * 5.0
    np.testing.assert_allclose(d["trajectory"], expected, atol=0.00015, rtol=0)
    v = d["images"]
    ensure(
        v.shape == (SIZE, 2, 64, 64, 3)
        and v.dtype == np.uint8
        and np.all(np.any(v[:, 0] != v[:, 1], axis=(1, 2, 3))),
        "Missing demonstration",
    )


def read():
    r = json.loads(BANK.with_suffix(".json").read_text())
    ensure(
        r["file"] == digest(BANK) and r["code"] == digest(__file__) and r["passes"] == 2,
        "Changed scene bank",
    )
    with np.load(BANK, allow_pickle=False) as f:
        d = dict(f)
    verify(d)
    return d


def collect():
    from stable_worldmodel.envs.two_room import env

    d = design()
    v = observe(d, environment())
    other = observe(d, environment())
    for k in v:
        np.testing.assert_array_equal(v[k], other[k])
    d.update(v)
    verify(d)
    store(BANK, **d)
    meta = dict(
        code=digest(__file__), file=digest(BANK), environment=digest(env.__file__), passes=2
    )
    BANK.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    read()
    print(meta)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    collect()
