"""Disjoint door cases and an open-space test of interpolated headings."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from . import speech_world as room
from . import turn_world as old
from .robot_data import ensure, store

ROOT = old.ROOT.parent / "compass_transfer"
COUNT = 92
SEED = 316827
DIRECTIONS = 16
INDEX = np.array([0, 8, 4, 12])


def used():
    return (
        old.cw.reserved()
        | {tuple(z[2]) for z in old.cw.sample()}
        | {tuple(z[2]) for z in old.design()}
    )


def doors():
    exclude = used()
    with patch.object(old, "COUNT", 400), patch.object(old, "SEED", SEED):
        seen = old.design()
    cases = []
    for i in range(COUNT):
        while True:
            world = seen.pop(0)
            if (
                tuple(world[2]) not in exclude
                and world[0] == i % 2
                and world[1] == (-1, 1)[(i // 2) % 2]
            ):
                cases.append(world)
                exclude.add(tuple(world[2]))
                break
    return cases


def circle():
    exclude = used() | {tuple(c[2]) for c in doors()}
    rng = np.random.default_rng(SEED + 1)
    for j in range(COUNT):
        axis = j % 2
        sign = (-1, 1)[j // 2 % 2]
        while True:
            q = 112 - sign * 51
            along = int(rng.integers(62, 163))
            start = (q, along) if axis == 0 else (along, q)
            if start not in exclude:
                exclude.add(start)
                break
        yield (
            axis,
            np.asarray(start, np.float32),
            along,
            int(rng.integers(2**31 - 1)),
            rng.permutation(DIRECTIONS),
        )


def headings():
    phi = np.arange(DIRECTIONS) * 2 * np.pi / DIRECTIONS
    result = np.stack((np.cos(phi), np.sin(phi)), axis=1)
    result[np.abs(result) < 1.0e-10] = 0
    return result.astype(np.float32)


def open_cases():
    import cv2
    from stable_worldmodel.envs.two_room.env import TwoRoomEnv

    motions = np.repeat(headings()[:, None], 8, axis=1)
    env = TwoRoomEnv(render_target=False)
    cases = []
    for axis, start, door, seed, order in circle():
        traces = []
        frame = None
        for plan in motions[order]:
            room.reset(env, axis, start, door, seed)
            rgb = env.render()
            ensure(frame is None or np.array_equal(frame, rgb), "Changing image before motion")
            frame = rgb
            traces.append(np.stack([env.step(u)[-1]["proprio"].copy() for u in plan]))
        img = cv2.resize(
            cv2.resize(frame, (112, 112), interpolation=cv2.INTER_AREA),
            (64, 64),
            interpolation=cv2.INTER_AREA,
        )
        goals = start + 40 * headings()
        gap = np.linalg.norm(np.asarray(traces)[None, :, -1] - goals[:, None], axis=-1)
        cases.append(
            dict(
                images=img,
                state=start,
                plan=motions[order],
                trajectory=np.stack(traces),
                goal=goals,
                hit=gap < room.RADIUS,
                seed=np.asarray(seed),
                door=np.asarray(door),
            )
        )
    env.close()
    return {k: np.stack([p[k] for p in cases]) for k in cases[0]}


def check(door, radial):
    starts = {tuple(v) for ds in (door, radial) for v in ds["state"]}
    ensure(len(starts) == COUNT * 2 and starts.isdisjoint(used()), "Overlapping starts")
    for k, (axis, _, start, places, seed, order) in enumerate(doors()):
        np.testing.assert_array_equal(door["state"][k], start)
        np.testing.assert_array_equal(door["label"][k], 2 * axis + np.arange(2))
        np.testing.assert_array_equal(door["plan"][k], room.programs()[order])
        np.testing.assert_array_equal(
            door["goal"][k], start + room.DISTANCE * room.AXES[door["label"][k]]
        )
        np.testing.assert_array_equal(door["doors"][k], places)
        ensure(door["seed"][k] == seed, "Wrong scene")
    for k, (_, start, place, seed, order) in enumerate(circle()):
        np.testing.assert_array_equal(radial["state"][k], start)
        np.testing.assert_array_equal(radial["goal"][k], start + 40 * headings())
        np.testing.assert_array_equal(
            radial["plan"][k], np.repeat(headings()[order, None], 8, axis=1)
        )
        np.testing.assert_array_equal(radial["hit"][k], np.eye(DIRECTIONS, dtype=bool)[:, order])
        ensure(radial["door"][k] == place and radial["seed"][k] == seed, "Wrong circle")
    delta = door["trajectory"][:, :, None, :, -1] - door["goal"][:, None, :, None, :]
    np.testing.assert_array_equal(door["hit"], np.linalg.norm(delta, axis=-1) < room.RADIUS)
    delta = radial["trajectory"][:, None, :, -1] - radial["goal"][:, :, None, :]
    np.testing.assert_array_equal(radial["hit"], np.linalg.norm(delta, axis=-1) < room.RADIUS)
    expected = radial["state"][:, None, None, :] + 5 * radial["plan"].cumsum(2)
    np.testing.assert_allclose(expected, radial["trajectory"], rtol=0, atol=1.0e-4)
    np.testing.assert_array_equal(headings()[INDEX], room.AXES)


def collect():
    cases = doors()
    with patch.object(room, "design", lambda _: cases):
        door = room.collect("transfer")
    radial = open_cases()
    check(door, radial)
    store(ROOT / "doors.npz", **door)
    store(ROOT / "circle.npz", **radial)


if __name__ == "__main__":
    collect()
