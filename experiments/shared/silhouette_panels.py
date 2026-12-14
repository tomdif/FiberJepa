"""Native, rotated and reflected camera boundaries for the fixed contact comparison."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache

import numpy as np

from . import combined_panels, outline_cases
from . import silhouette_cases as tasks
from . import silhouette_retain as retain
from . import v2_panels as common
from .transcript import check, sha

NATIVE = common.NATIVE
TILTED = common.TILTED
CHECKS = common.CHECKS
MIRROR = "mirror"
PUSH = NATIVE + (MIRROR,) + TILTED
PANELS = PUSH + CHECKS
BATCH = common.BATCH
SEED = 682957243
BUDGET = {p: common.BUDGET.get(p, 90) for p in PANELS}
COUNTS = {p: common.COUNTS.get(p, 512) for p in PANELS}


def body(p):
    return "corner" if p == MIRROR else p.removeprefix("tilt_")


def inputs(p):
    if p in CHECKS:
        return [retain.location(p)]
    check(p in PUSH, "Unknown panel")
    return [tasks.location(body(p), j) for j in range(4)]


@lru_cache
def draw(p):
    rows = retain.read_cases(p) if p in CHECKS else tasks.read_cases(body(p))
    check(len(rows) == COUNTS[p], "Task count")
    return rows


def identity(p, i):
    row = draw(p)[i]
    if p in retain.ARCHIVE:
        return row["row"], row["episode"], row["start"], row["group"]
    return 2 * i, i, 0, row["kind"]


def spec(p):
    ref = common.spec(body(p))
    return dict(ref, panel=p, seed=SEED, sources=[str(f) for f in inputs(p)])


class Reflected:
    """The learner interacts in image axes. The simulator runs in native axes."""

    def __init__(self, env):
        self.env = env

    def render(self):
        return tasks.mirror(self.env.render())

    def step(self, cmd):
        return self.env.step(tasks.reflection(cmd))


class Corners(combined_panels.Constructed):
    def __init__(self, rows, images):
        for r, pair in zip(rows, images, strict=True):
            check(r["frames"] == [sha(x.tobytes()) for x in pair], "Original pixels")
        entries = [dict(r, frames=r["reflected"]) for r in rows]
        super().__init__("push", entries, tasks.mirror(images))

    def configure(self, env, row, d, seed):
        check(row % 2 == 0 and d == 1 and isinstance(env, Reflected), "Mirror pair")
        r = self.cases[row // 2]
        outline_cases.reset(
            env.env, r["shape"], r["seed"], np.asarray(r["initial"]), np.asarray(r["goal"])
        )
        check(np.array_equal(env.render(), self.images[row]), "Reset reflection")


@contextmanager
def scene(p):
    if p in retain.ARCHIVE:
        from fiber.data import Archive

        from .confirm import Cached

        with Archive(p) as db:
            yield Cached(db, draw(p))
        return
    pages = []
    for f in inputs(p):
        with np.load(tasks.CACHE / (f.stem + ".npz"), allow_pickle=False) as data:
            pages.append(data["rgb"])
    rgb = np.concatenate(pages)
    del pages
    if p == MIRROR:
        yield Corners(draw(p), rgb)
    elif p in PUSH:
        yield common.Pairs(p, draw(p), rgb)
    else:
        yield combined_panels.Constructed(p, draw(p), rgb)


@contextmanager
def pool(p):
    with common.pool(body(p) if p == MIRROR else p, BATCH, False) as envs:
        yield [Reflected(e) for e in envs] if p == MIRROR else envs


def commands(r, p, i):
    hit = r["first_hit"]
    check(type(hit) is int and 0 <= hit <= BUDGET[p] and r["success"] is bool(hit), "First hit")
    check((r["row"], r["episode"], r["start"]) == identity(p, i)[:3], "Task identity")
    raw = np.asarray(r["actions"], dtype="<f4")
    check(
        raw.shape == (hit or BUDGET[p], 5 if p == "cube" else 2)
        and np.abs(raw).max() <= 1.000001
        and np.array_equal(raw, r["actions"]),
        "Request bounds or precision",
    )
    pad = np.pad(raw, ((0, BUDGET[p] - len(raw)), (0, 0)))
    check(sha(pad.tobytes()) == r["actions_sha256"], "Requested stream")
    applied = tasks.reflection(raw) if p == MIRROR else raw
    return applied.astype("<f8")


def audit(r, p, i):
    applied = commands(r, p, i)
    check(sha(applied.tobytes()) == r["applied_sha256"], "Applied stream")
    return applied


def collect(actor, db, p):
    from fiber.evaluate import solve_batch

    cfg = spec(p)
    records = []
    with pool(p) as envs:
        for i in range(0, len(db.rows), BATCH):
            got, _ = solve_batch(
                actor,
                db,
                db.rows[i : i + BATCH],
                SEED + i,
                d=cfg["offset"],
                budget=cfg["limit"],
                commit=actor.step,
                history=False,
                save_actions=True,
                pool=envs,
            )
            for j, r in enumerate(got, i):
                r["applied_sha256"] = sha(commands(r, p, j).tobytes())
            records.extend(got)
    return records


def replay(db, records, p):
    """Only recorded requests are needed to reproduce a first hit in new worlds."""
    cfg = spec(p)
    check(len(records) == len(db.rows) == COUNTS[p], "Panel length")
    with pool(p) as envs:
        for i, r in enumerate(records):
            applied = audit(r, p, i)
            u = np.asarray(r["actions"], dtype="<f8") if p == MIRROR else applied
            if p == MIRROR:
                check(tasks.reflection(u).tobytes() == applied.tobytes(), "Wrong physical transfer")
            env = envs[i % BATCH]
            db.configure(env, int(db.rows[i]), cfg["offset"], SEED + i)
            hit = 0
            for t, a in enumerate(u, 1):
                _, _, done, stop, _ = env.step(a)
                check(not stop, "Truncated")
                if done:
                    hit = t
                    break
            check(hit == r["first_hit"], f"Replay mismatch at {p}/{i}")
