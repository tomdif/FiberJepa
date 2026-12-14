"""Blindly replay, or keep controlling after the same object displacement.

No method is told which block moved. The assignment view is used only
by the external disturbance. It never changes a task or a scoring target.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import chunk, trial
from . import kinetic_study as source
from . import protocol as p

START = 200
N = 8
LIMIT = p.CAP[N]
STEP = chunk.SIZE
INSIDE = 0.04
HELPER = "f86061cbcb3ad294dd8db05e20d38a42e24462816b4e5d9de9a058427b9b5385"
ROOT = p.ROOT / "recovery"
LOCK = Path("benchmarks/packing/recovery.json")
ARMS = ("joint", "numeric", "tape", "demo")


def key(g, t):
    return ("joint", N, g, t)


def spec():
    return dict(
        parent=source.verify(),
        script=p.digest(__file__),
        helper=HELPER,
        arms=list(ARMS),
        upstream=p.REV,
        command=START,
        shift=0.15,
        seed_offset=1337,
        ledgers={
            f"{g}_{t}": p.digest(source.paths(*key(g, t))[1]) for g in p.GROUPS for t in range(1, 6)
        },
        primary=["joint", "tape", "first_hit"],
    )


def verify():
    p.check(spec() == json.loads(LOCK.read_text()), "Changed intervention or base data")


@lru_cache
def helper():
    target = p.SOURCE / "sim_envs.py"
    p.check(p.digest(target) == HELPER, "Different helper")
    from artifacts.w0.source import sim_envs

    p.check(Path(sim_envs.__file__).resolve() == target.resolve(), "Wrong disturbance import")
    return sim_envs.poke_cube_in_env


class Assigned:
    """Offer only cubes already inside the benchmark's success radius.

    The helper normally uses a wider radius and an unpermuted goal
    array. Only its local selection table sees this temporary view.
    """

    def __init__(self, base, targets, valid):
        self.base = base
        selected = targets.copy()
        selected[~valid, 0] += 4
        self.cur_task_info = dict(goal_xyzs=selected)

    @property
    def unwrapped(self):
        return self

    def __getattr__(self, k):
        return getattr(self.base, k)


def actual(b):
    return np.array([b._data.joint(f"object_joint_{i}").qpos[:3].copy() for i in range(N)])


def displace(env, seed, raw):
    b = env.unwrapped
    start = actual(b)
    target = b._data.mocap_pos[b._cube_target_mocap_ids].copy()
    listed = np.asarray(b.cur_task_info["goal_xyzs"]).copy()
    before = np.array(b._compute_successes(), bool)
    np.testing.assert_array_equal(before, np.linalg.norm(start - target, axis=1) <= INSIDE)
    p.check(before.any(), "No placement at command 200")
    handle = env if raw else Assigned(b, target, before)
    j, x, _ = helper()(handle, N, np.random.default_rng(seed + 1337), dist_m=0.15)
    p.check(0 <= j < N, "Cube ID")
    end = actual(b)
    mask = np.arange(N) != j
    np.testing.assert_array_equal(start[mask], end[mask])
    np.testing.assert_array_equal(listed, b.cur_task_info["goal_xyzs"])
    np.testing.assert_array_equal(target, b._data.mocap_pos[b._cube_target_mocap_ids])
    after = np.asarray(b._compute_successes(), bool)
    p.check(raw or (before[j] and not after[j]), "Disturbance failed to break a solved placement")
    p.check(np.linalg.norm((start - end)[j, :2]) >= 0.08 - 1e-10, "Short displacement")
    obs = b.compute_observation()
    np.testing.assert_array_equal(obs.astype(np.float32), x)
    return dict(
        chosen=j,
        start=start,
        post=end,
        target=target,
        listed=listed,
        before=before,
        after=after,
        shifted=obs,
    )


def switch(actor, other):
    """Carry the complete planner state and actual last commands across the switch."""
    actor.system = other
    actor.ctrl.net = other.motor
    return actor


def past(env, seed, t, goal, us, xs, actor):
    x, g = p.reset(env, N, seed, t)
    np.testing.assert_array_equal(g, goal)
    if actor is not None:
        actor.reset()
    for k in range(START):
        if k % STEP == 0:
            np.testing.assert_array_equal(xs[k // STEP], x)
            if actor is not None:
                proposal = actor(x.copy(), g.copy())[0]
                np.testing.assert_array_equal(proposal, us[k : k + STEP])
        x, _, stop = p.step(env, us[k].copy())
        p.check(not stop, "Premature termination")
    np.testing.assert_array_equal(x, xs[START // STEP])
    return x


def run(env, arm, seed, t, goal, us, xs, saved=None):
    """When saved is supplied, never instantiate a controller."""
    live = arm != "tape" and saved is None
    actor = source.planner("joint", N) if live else None
    pre = past(env, seed, t, goal, us, xs, actor)
    q = displace(env, seed, arm == "demo")
    x = q["shifted"]
    if live and arm == "numeric":
        actor = switch(actor, source.agent("numeric"))
    j = q["chosen"]
    target = q["target"][j]
    cube = env.unwrapped._data.joint(f"object_joint_{j}")
    track = []
    chunks = []
    inputs = []
    commands = []
    for k in range(START, LIMIT, STEP):
        inputs.append(x.copy())
        if saved is not None:
            u = saved[(k - START) // STEP]
        elif live:
            u = actor(x.copy(), goal.copy())[0]
        else:
            u = np.zeros((STEP, 5), np.float32)
            piece = us[k : k + STEP]
            u[: len(piece)] = piece
        p.check(
            u.shape == (STEP, 5)
            and u.dtype == np.float32
            and np.isfinite(u).all()
            and abs(u).max() <= 1,
            "Invalid actions",
        )
        chunks.append(u.copy())
        for a in u[: LIMIT - k]:
            x, ok, stop = p.step(env, a.copy())
            commands.append(a.copy())
            track.append(float(np.linalg.norm(cube.qpos[:3] - target)))
            if stop:
                break
        if stop:
            break
    length = len(commands)
    p.check(stop and (ok or START + length == LIMIT), "Truncated run")
    p.check(
        (track[-1] <= INSIDE) == bool(env.unwrapped._compute_successes()[j]), "Moved cube score"
    )
    return dict(
        seed=seed,
        pre=pre,
        **q,
        inputs=np.stack(inputs),
        queries=len(inputs),
        chunks=np.stack(chunks),
        actions=np.stack(commands),
        distance=np.asarray(track),
        executed=length,
        solved=ok,
        end=x,
    )


VAR = {"inputs": "queries", "chunks": "queries", "actions": "executed", "distance": "executed"}


def pack(rows):
    return {k: (np.concatenate if k in VAR else np.stack)([d[k] for d in rows]) for k in rows[0]}


def paths(arm, g, t):
    stem = ROOT / arm / f"{g}_{t}"
    return tuple(stem.with_suffix(s) for s in (".npz", ".json", ".replay"))


def validate(arm, d, parent):
    count = d["executed"]
    total = int(count.sum())
    j = d["chosen"]
    r = np.arange(10)
    p.check(j.shape == (10,) and j.dtype.kind in "iu" and ((j >= 0) & (j < N)).all(), "Chosen")
    p.check(all(np.isfinite(x).all() for x in d.values()), "Nonfinite data")
    p.check(
        count.shape == (10,)
        and ((count > 0) & (count <= LIMIT - START)).all()
        and (d["solved"] | (count + START == LIMIT)).all()
        and d["actions"].shape == (total, 5)
        and d["actions"].dtype == np.float32
        and d["inputs"].shape == (d["queries"].sum(), 19 + 9 * N)
        and d["chunks"].shape == (d["queries"].sum(), STEP, 5)
        and np.abs(d["chunks"]).max() <= 1
        and d["distance"].shape == (total,)
        and (d["distance"] >= 0).all(),
        "Invalid run",
    )
    np.testing.assert_array_equal(d["queries"], (count + STEP - 1) // STEP)
    np.testing.assert_array_equal(d["seed"], parent["seed"])
    for a, b in (("before", "start"), ("after", "post")):
        np.testing.assert_array_equal(d[a], np.linalg.norm(d[b] - d["target"], axis=2) <= INSIDE)
    if arm != "demo":
        p.check(d["before"][r, j].all() and not d["after"][r, j].any(), "Wrong disruption")
    for a, b in (("pre", "start"), ("shifted", "post")):
        pos = np.stack([p.positions(x) for x in d[a]]) * 0.1 + np.array([0.425, 0, 0])
        np.testing.assert_allclose(pos, d[b], rtol=0, atol=1e-10)
    others = j[:, None] != np.arange(N)
    np.testing.assert_array_equal(d["start"][others], d["post"][others])
    shift = np.linalg.norm((d["start"] - d["post"])[r, j, :2], axis=1)
    # Projection onto a closed rectangle is non-expanding between
    # projected points. The actual start can be outside that rectangle.
    xy = d["start"][r, j, :2]
    dest = d["post"][r, j, :2]
    lo, hi = np.array([0.310, -0.240]), np.array([0.535, 0.240])
    gap = np.linalg.norm(xy - np.clip(xy, lo, hi), axis=1)
    np.testing.assert_allclose(dest, np.clip(dest, lo, hi), atol=1e-12, rtol=0)
    p.check(((shift >= 0.08 - 1e-10) & (shift <= 0.15 + gap + 1e-10)).all(), "Wrong shift")
    grouped = [trial.split_arrays(d, k, n) for k, n in VAR.items()]
    old = trial.split_arrays(parent, "actions", "length")
    prior = trial.split_arrays(parent, "inputs", "queries")
    for i, (inputs, chunks, commands, dist) in enumerate(zip(*grouped, strict=True)):
        np.testing.assert_array_equal(inputs[0], d["shifted"][i])
        np.testing.assert_array_equal(prior[i][START // STEP], d["pre"][i])
        np.testing.assert_array_equal(chunks.reshape(-1, 5)[: len(commands)], commands)
        if arm == "tape":
            flat = chunks.reshape(-1, 5)
            prev = old[i][START : START + len(flat)]
            np.testing.assert_array_equal(flat[: len(prev)], prev)
            p.check(not flat[len(prev) :].any(), "Extra instructions on tape")
        p.check(not d["solved"][i] or dist[-1] <= INSIDE, "Incomplete first hit")


def receipt(m, g, t, path, h):
    return dict(
        arm=m, group=g, task=t, provider=h["data"], lock=p.digest(LOCK), sha256=p.digest(path)
    )


def read(m, g, t, parent, h):
    path, a, _ = paths(m, g, t)
    p.check(json.loads(a.read_text()) == receipt(m, g, t, path, h), "Ledger mismatch")
    with np.load(path, allow_pickle=False) as obj:
        d = dict(obj)
    validate(m, d, parent)
    return d


def stamp(d, a):
    return dict(
        receipt=p.digest(a),
        steps=int(10 * START + d["executed"].sum()),
        selected=p.key(d["chosen"], d["start"], d["post"]),
        issued=p.key(d["actions"]),
        terminal=p.key(d["end"], d["distance"], d["solved"]),
    )


def worker(args):
    mode, m, g, t = args
    env = trial.fixture(N)
    parent, h = source.read(key(g, t))
    path, a, z = paths(m, g, t)
    if mode == "run" and a.exists():
        data = read(m, g, t, parent, h)
    else:
        verify_tape = mode == "replay"
        if verify_tape:
            data = read(m, g, t, parent, h)
            saved = trial.split_arrays(data, "chunks", "queries")
        else:
            saved = [None] * 10
        cmd = trial.split_arrays(parent, "actions", "length")
        views = trial.split_arrays(parent, "inputs", "queries")
        rebuilt = pack(
            [
                run(env, m, int(seed), t, parent["goal"][i], cmd[i], views[i], saved[i])
                for i, seed in enumerate(parent["seed"])
            ]
        )
        if verify_tape:
            p.check(set(data) == set(rebuilt), "Changed coverage")
            for k in data:
                np.testing.assert_array_equal(data[k], rebuilt[k], err_msg=k)
            source.emit(z, stamp(data, a))
        else:
            data = rebuilt
            validate(m, data, parent)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **data)
            tmp.replace(path)
            source.emit(a, receipt(m, g, t, path, h))
    return (m, g, t, int(data["solved"].sum()), int(data["executed"].sum()))


def main(a):
    if a.op == "lock":
        p.check(not ROOT.exists(), "Already run")
        with LOCK.open("x") as f:
            json.dump(spec(), f, indent=2)
            f.write("\n")
        verify()
        print(p.digest(LOCK))
        return
    verify()
    helper()
    jobs = [(a.op, m, g, t) for g in p.GROUPS for t in range(1, 6) for m in ARMS]
    start = time.monotonic()
    with multiprocessing.get_context("forkserver").Pool(a.workers) as pool:
        for i, v in enumerate(pool.imap_unordered(worker, jobs), 1):
            print(f"{i}/{len(jobs)}", a.op, *v, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("op", choices=("lock", "run", "replay"))
    q.add_argument("--workers", type=int, default=1)
    main(q.parse_args())
