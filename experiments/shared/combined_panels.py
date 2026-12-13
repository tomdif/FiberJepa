"""Evaluator-only image sources, physical resets and actuator maps for all six panels."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from . import combined_archive as joint
from . import combined_push as pushes
from . import combined_rooms as rooms
from .combined_map import apply
from .transcript import check, sha

PANELS = ("push", "coupled", "tworoom", "fourroom", "reacher", "cube")
TASK = {p: "pusht" if p in PANELS[:2] else p for p in PANELS}
SIZES = {p: 2048 if TASK[p] == "pusht" else 512 for p in PANELS}
BUDGET = dict(push=90, coupled=90, tworoom=90, fourroom=210, cube=50, reacher=50)
WIDTH = {p: 5 if p == "cube" else 2 for p in PANELS}
SEED = 68070093
BATCH = 16


@lru_cache
def draw(panel):
    if panel in joint.SEEDS:
        cases = joint.read_cases(panel)
    elif panel in rooms.SEEDS:
        cases = rooms.read_cases(panel)
    elif panel == "push":
        cases = pushes.read_cases()
    elif panel == "coupled":
        cases = draw("push")
    else:
        raise ValueError("Unknown draw")
    check(len(cases) == SIZES[panel], "Draw size")
    return cases


def filenames(panel):
    if panel in joint.SEEDS:
        return [joint.location(panel)]
    if panel in rooms.SEEDS:
        return [rooms.location(panel)]
    return [pushes.location(j) for j in range(4)]


def identity(panel, i):
    r = draw(panel)[i]
    if panel in joint.SEEDS:
        return r["row"], r["episode"], r["start"], r["group"]
    return 2 * i, i, 0, r["kind"]


def specification(panel):
    return dict(
        task=TASK[panel],
        n=SIZES[panel],
        limit=BUDGET[panel],
        batch=BATCH,
        seed=SEED,
        history=False,
        offset=25 if panel in joint.SEEDS else 1,
        width=WIDTH[panel],
        frames=[str(p) for p in filenames(panel)],
    )


class Coupled:
    """Only the caller implementing the simulator can see the transformation."""

    def __init__(self, env):
        self.env = env

    def render(self):
        return self.env.render()

    def step(self, u):
        return self.env.step(apply(u, self.phase))


class Constructed:
    """Each pair has two local image indices. No intermediate witness frames exist here."""

    def __init__(self, panel, records, images):
        self.panel = panel
        self.task = TASK[panel]
        self.cases = records
        self.rows = np.arange(len(records)) * 2
        self.act = np.empty((0, 2), dtype=np.float32)
        self.episodes = SimpleNamespace(
            ep=np.repeat(np.arange(len(records)), 2), st=np.tile(np.arange(2), len(records))
        )
        check(images.shape == (len(records), 2, 224, 224, 3) and images.dtype == np.uint8, "RGB")
        for pair, r in zip(images, records, strict=True):
            check([sha(x.tobytes()) for x in pair] == r["frames"], "Image changed")
        self.images = images.reshape(-1, 224, 224, 3)
        self.images.flags.writeable = False

    def frames(self, ids):
        return self.images[ids].copy()

    def configure(self, env, row, d, seed):
        from .arrangements import reset

        check(row % 2 == 0 and d == 1, "Frame pair")
        i = row // 2
        r = self.cases[i]
        if self.panel == "coupled":
            if isinstance(env, Coupled):
                env.phase = i % 4
                env = env.env
        if self.task == "pusht":
            reset(env, r["seed"], np.asarray(r["initial"]), np.asarray(r["goal"]))
        else:
            rooms.reset(env, self.task, r)
        check(np.array_equal(env.render(), self.images[row]), "Reset differs from input")


def rgb_cache(panel):
    pieces = []
    for file in filenames(panel):
        with np.load(pushes.CACHE / (file.stem + ".npz"), allow_pickle=False) as f:
            pieces.append(f["rgb"])
    return np.concatenate(pieces)


@contextmanager
def scene(panel):
    if panel in joint.SEEDS:
        from fiber.data import Archive

        from .confirm import Cached

        with Archive(panel) as db:
            yield Cached(db, draw(panel))
    else:
        yield Constructed(panel, draw(panel), rgb_cache(panel))


@contextmanager
def pool(panel, n, wrapped):
    from fiber.evaluate import close_env, make_env

    if panel == "fourroom":
        from fiber.hbench import make as make_env

    envs = []
    try:
        for _ in range(n):
            envs.append(make_env(TASK[panel]))
        if wrapped and panel == "coupled":
            yield [Coupled(e) for e in envs]
        else:
            yield envs
    finally:
        for e in envs:
            close_env(e)


def actions(r, panel, i):
    t = r["first_hit"]
    check(type(t) is int and 0 <= t <= BUDGET[panel] and r["success"] is bool(t), "First hit")
    check((r["row"], r["episode"], r["start"]) == identity(panel, i)[:3], "Case")
    raw = np.asarray(r["actions"], dtype="<f4")
    check(
        raw.shape == (t or BUDGET[panel], WIDTH[panel]) and np.abs(raw).max() <= 1.000001,
        "Requested actions",
    )
    check(np.array_equal(raw, r["actions"]), "Request precision")
    padding = ((0, BUDGET[panel] - len(raw)), (0, 0))
    check(sha(np.pad(raw, padding).tobytes()) == r["actions_sha256"], "Requests digest")
    return apply(raw, i % 4 if panel == "coupled" else None)


def audit(r, panel, i):
    u = actions(r, panel, i)
    check(sha(u.astype("<f8").tobytes()) == r["applied_sha256"], "Effective actions")
    return u


def collect(actor, db, panel):
    from fiber.evaluate import solve_batch

    cfg = specification(panel)
    records = []
    with pool(panel, BATCH, True) as envs:
        for i in range(0, len(db.rows), BATCH):
            got, _ = solve_batch(
                actor,
                db,
                db.rows[i : i + BATCH],
                SEED + i,
                d=cfg["offset"],
                budget=BUDGET[panel],
                commit=actor.step,
                history=False,
                save_actions=True,
                pool=envs,
            )
            for j, r in enumerate(got, i):
                u = actions(r, panel, j)
                r["applied_sha256"] = sha(u.astype("<f8").tobytes())
            records.extend(got)
    return records


def replay(db, records, panel):
    """Use new native environments and only the stored requests."""
    cfg = specification(panel)
    check(len(records) == len(db.rows), "Partial panel")
    with pool(panel, BATCH, False) as envs:
        for i, r in enumerate(records):
            u = audit(r, panel, i)
            env = envs[i % BATCH]
            db.configure(env, int(db.rows[i]), cfg["offset"], SEED + i)
            first = 0
            for t, cmd in enumerate(u, 1):
                _, _, done, stop, _ = env.step(cmd)
                check(not stop, "Truncated")
                if done:
                    first = t
                    break
            check(first == r["first_hit"], f"Unreproducible first hit {panel}/{i}")
