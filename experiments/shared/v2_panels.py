"""Shared simulator boundary for independently drawn image-control comparisons."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache

import numpy as np

from . import actuation, combined_panels, outline_cases, outline_retain, reversal_cases
from .outline_camera import Camera
from .transcript import check, sha

ACTUATION = actuation.CONDITIONS
NATIVE = tuple(outline_cases.SHAPES)
TILTED = tuple("tilt_" + k for k in NATIVE)
CHECKS = tuple(outline_retain.SEEDS)
PUSH = NATIVE + TILTED
OUTLINES = PUSH + CHECKS
PANELS = OUTLINES + ACTUATION
BATCH = 16
SEED = 82901042
BUDGET = {p: combined_panels.BUDGET.get(p, 90) for p in PANELS}
COUNTS = {
    p: 4 * outline_cases.PER[p.removeprefix("tilt_")]
    if p in PUSH
    else 512
    if p in CHECKS
    else reversal_cases.N
    for p in PANELS
}


def inputs(p):
    if p in CHECKS:
        return [outline_retain.location(p)]
    if p in ACTUATION:
        return [reversal_cases.CASES, reversal_cases.PROOF]
    check(p in PUSH, "Unrecognized source")
    return [outline_cases.location(p.removeprefix("tilt_"), j) for j in range(4)]


@lru_cache
def draw(p):
    if p in CHECKS:
        rows = outline_retain.read_cases(p)
    elif p in TILTED:
        return draw(p.removeprefix("tilt_"))
    elif p in NATIVE:
        rows = outline_cases.read_cases(p)
    elif p in ACTUATION:
        if p != ACTUATION[0]:
            return draw(ACTUATION[0])
        rows, _ = reversal_cases.cases()
    else:
        raise ValueError("Unrecognized source")
    check(len(rows) == COUNTS[p], "Task count")
    return rows


def identity(p, i):
    row = draw(p)[i]
    if p in outline_retain.ARCHIVE:
        return row["row"], row["episode"], row["start"], row["group"]
    return i * (reversal_cases.GOAL + 1 if p in ACTUATION else 2), i, 0, row["kind"]


def spec(p):
    return dict(
        panel=p,
        task=p if p in CHECKS else "pusht",
        n=COUNTS[p],
        limit=BUDGET[p],
        offset=25 if p in outline_retain.ARCHIVE else reversal_cases.GOAL if p in ACTUATION else 1,
        width=5 if p == "cube" else 2,
        batch=BATCH,
        seed=SEED,
        history=False,
        sources=[str(f) for f in inputs(p)],
    )


class Projected:
    """A native world with a fixed image transformation, never passed to a policy."""

    def __init__(self, env):
        self.env = env
        self.camera = None

    def render(self):
        return self.camera(self.env.render())

    def step(self, cmd):
        return self.env.step(cmd)


class Pairs(combined_panels.Constructed):
    def __init__(self, p, rows, images):
        if p in TILTED:
            for r, pair in zip(rows, images, strict=True):
                check(r["frames"] == [sha(x.tobytes()) for x in pair], "Native pair changed")
                camera = Camera(r["camera"])
                pair[:] = np.stack([camera(x) for x in pair])
            rows = [dict(r, frames=r["tilted"]) for r in rows]
        super().__init__("push", rows, images)
        self.panel = p

    def configure(self, env, row, d, seed):
        check(row % 2 == 0 and d == 1, "Expected a single frame pair")
        r = self.cases[row // 2]
        native = env
        if self.panel in TILTED:
            check(isinstance(env, Projected), "Missing projected view")
            env.camera = Camera(r["camera"])
            native = env.env
        outline_cases.reset(
            native, r["shape"], r["seed"], np.asarray(r["initial"]), np.asarray(r["goal"])
        )
        check(np.array_equal(env.render(), self.images[row]), "Different initial pixels")


@contextmanager
def scene(p):
    if p in outline_retain.ARCHIVE:
        from fiber.data import Archive

        from .confirm import Cached

        with Archive(p) as db:
            yield Cached(db, draw(p))
    elif p in ACTUATION:
        yield reversal_cases.Draw()
    else:
        pages = []
        for f in inputs(p):
            with np.load(outline_cases.CACHE / (f.stem + ".npz"), allow_pickle=False) as data:
                pages.append(data["rgb"])
        rgb = np.concatenate(pages)
        del pages
        if p in PUSH:
            yield Pairs(p, draw(p), rgb)
        else:
            yield combined_panels.Constructed(p, draw(p), rgb)


@contextmanager
def pool(p, n, live):
    with combined_panels.pool(p if p in CHECKS else "push", n, False) as envs:
        if p in TILTED:
            yield [Projected(e) for e in envs]
        elif p in ACTUATION and live:
            yield [actuation.Modified(e) for e in envs]
        else:
            yield envs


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
    applied = actuation.apply(raw, p, i) if p in ACTUATION else raw
    return applied.astype("<f8")


def audit(r, p, i):
    applied = commands(r, p, i)
    check(sha(applied.tobytes()) == r["applied_sha256"], "Applied stream")
    return applied


def collect(actor, db, p):
    from fiber.evaluate import solve_batch

    cfg = spec(p)
    source = actuation.Scenes(db, p) if p in ACTUATION else db
    records = []
    with pool(p, BATCH, True) as envs:
        for i in range(0, len(db.rows), BATCH):
            got, _ = solve_batch(
                actor,
                source,
                source.rows[i : i + BATCH],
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
    with pool(p, BATCH, False) as envs:
        for i, r in enumerate(records):
            u = audit(r, p, i)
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
