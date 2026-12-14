"""Matched visual switch execution, action replay and independent proposal reconstruction."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from functools import lru_cache

import numpy as np
import torch

from fiberjepa import kinematics, motor, motor_stream, switch_vision, switches

from . import (
    event_fit,
    kinetic,
    kinetic_study,
    lights,
    lights_fit,
    press,
    reference,
    trial,
)
from . import protocol as p

ROOT = p.ROOT / "press"
LOCK = reference.DIR / "press.json"
PER = 10
VARIABLE = {
    "length": ("actions", "arm", "choice", "stage"),
    "count": ("when", "after"),
    "views": ("scan", "rgb", "votes"),
    "attempts": ("attempt", "move", "evidence", "target"),
}
FIXED = (
    "seed",
    "initial",
    "end",
    "goal",
    "solved",
    "length",
    "count",
    "attempts",
    "views",
    "goal_image",
    "goal_votes",
    "rejected",
    "branches",
)
emit = kinetic_study.emit


def design():
    event_fit.report()
    return dict(
        phases=list(press.PHASES),
        groups=list(p.GROUPS),
        methods=list(press.METHODS),
        per=PER,
        cap=lights.CAP,
        arm=kinetic.SHA,
        instruments=p.digest(event_fit.LOCK),
        reset="evaluation",
        primary=["carry", "single", "success_points"],
        code={
            m.__name__: p.digest(m.__file__)
            for m in (
                press,
                event_fit,
                event_fit.frames,
                kinetic,
                lights,
                lights_fit,
                p,
                switches,
                switch_vision,
                motor_stream,
                motor,
                kinematics,
            )
        }
        | {"study": p.digest(__file__)},
    )


def verify():
    p.check(design() == json.loads(LOCK.read_text()), "Different execution protocol")
    return p.digest(LOCK)


def paths(name, g, t):
    file = ROOT / name / f"{g}_{t}"
    return tuple(file.with_suffix(ext) for ext in (".npz", ".json", ".replay", ".proposals"))


def hash_image(x):
    return np.frombuffer(bytes.fromhex(p.key(x)), np.uint8)


def collect(agent):
    return dict(
        attempts=len(agent.intended),
        rejected=agent.failed,
        branches=agent.branches,
        move=np.asarray(agent.intended, np.uint8),
        evidence=np.stack([v[1] for v in agent.scans]).astype(np.int16),
        target=np.stack([v[2] for v in agent.scans]),
    )


@lru_cache
def driver(name):
    return press.Planner(press.system() if name != "linear" else None, name)


@lru_cache
def fixture():
    return press.fixture()


def episode(name, g, t, i, *, tape=None, images=None, split="evaluation"):
    env, lens = fixture()
    seed = p.seed_for(g, t, i, split)
    x, goal, z = press.reset(env, lens, seed, t)
    start = x.copy()
    ctrl = driver(name) if tape is None else None
    if ctrl:
        a, b = ctrl.a, ctrl.b
        ctrl.reset(z)
    else:
        a, b = (event_fit.load(s)[0] for s in event_fit.RIGS)
    if images is not None:
        images.append(z)
    past = lights_fit.switches(x)[0]
    actions, arm, stage, choice = [], [], [], []
    when, changes, scan, rgb, votes, attempt = [], [], [], [], [], []

    def observe():
        picture = lens.view(0)
        if images is not None:
            images.append(picture)
        scan.append(len(actions))
        rgb.append(hash_image(picture))
        votes.append(a.votes(picture))
        return picture

    for k in range(lights.CAP):
        hand = x[:19].copy()
        arm.append(hand)
        if ctrl:
            if ctrl.stage == "observe":
                attempt.append(k)
            u, code = ctrl.step(hand, observe)
            stage.append(code)
            choice.append(ctrl.active)
        else:
            if len(scan) < tape["views"] and k == tape["scan"][len(scan)]:
                observe()
            u = tape["actions"][k].copy()
        actions.append(u)
        x, ok, stop = p.step(env, u)
        current = lights_fit.switches(x)[0]
        p.check(ok == np.array_equal(current, goal), "Inconsistent goal")
        if not np.array_equal(current, past):
            changes.append(current.copy())
            when.append(k + 1)
        past = current
        if stop:
            break
    p.check(stop and (ok or len(actions) == lights.CAP), "Unexpected stop")
    row = dict(
        seed=seed,
        initial=start,
        end=x,
        goal=goal,
        goal_image=hash_image(z),
        goal_votes=b.votes(z).astype(np.int16),
        solved=ok,
        length=len(actions),
        count=len(when),
        when=np.asarray(when, np.int32),
        after=np.asarray(changes, dtype=np.uint8).reshape(-1, 24),
        actions=np.stack(actions),
        arm=np.stack(arm),
        views=len(scan),
        scan=np.asarray(scan, np.int32),
        rgb=np.stack(rgb),
        votes=np.stack(votes).astype(np.int16),
    )
    if ctrl:
        row.update(
            collect(ctrl),
            attempt=np.asarray(attempt, np.int32),
            stage=np.asarray(stage, np.uint8),
            choice=np.asarray(choice, np.uint8),
        )
    return row


def pack(rows):
    return {k: (np.stack if k in FIXED else np.concatenate)([r[k] for r in rows]) for k in rows[0]}


def unpack(d):
    out = [{k: d[k][i] for k in FIXED} for i in range(PER)]
    for count, fields in VARIABLE.items():
        for name in fields:
            for r, x in zip(out, trial.split_arrays(d, name, count), strict=True):
                r[name] = x
    return out


def reconstruct(name, r):
    ctrl = driver(name)
    ctrl.begin(r["goal_votes"].astype(np.float32))
    idx = []

    def observe():
        idx.append(len(actions))
        return r["votes"][len(idx) - 1].astype(np.float32)

    actions, choice, stage, attempt = [], [], [], []
    for k, arm in enumerate(r["arm"]):
        if ctrl.stage == "observe":
            attempt.append(k)
        u, code = ctrl.advance(arm, observe)
        actions.append(u)
        choice.append(ctrl.active)
        stage.append(code)
    check = dict(
        **collect(ctrl),
        actions=np.stack(actions),
        choice=choice,
        stage=stage,
        attempt=attempt,
        scan=idx,
    )
    for k, v in check.items():
        np.testing.assert_array_equal(v, r[k], err_msg=k)
    return p.key(check["actions"])


def validate(d, name, g, t):
    p.check(set(d) == set(FIXED).union(*VARIABLE.values()), "Missing fields")
    p.check(
        d["seed"].tolist() == [p.seed_for(g, t, i) for i in range(PER)] and name in press.METHODS,
        "Wrong resets",
    )
    p.check(
        all(x.dtype.kind in "buif" and np.isfinite(x).all() for x in d.values()), "Invalid fields"
    )
    p.check(
        d["initial"].shape == d["end"].shape == (PER, 115)
        and d["goal"].shape == (PER, 24)
        and d["goal_image"].shape == (PER, 32),
        "Reset data",
    )
    p.check(
        d["actions"].shape == (d["length"].sum(), 5)
        and d["actions"].dtype == np.float32
        and abs(d["actions"]).max() <= 1,
        "Action shape",
    )
    for k, fields in VARIABLE.items():
        p.check(all(len(d[f]) == d[k].sum() for f in fields), "Inconsistent lengths")
    for r in unpack(d):
        length, reads, moves = int(r["length"]), int(r["views"]), int(r["attempts"])
        p.check(
            0 < length <= lights.CAP and (r["solved"] or length == lights.CAP) and moves >= 1,
            "Budget",
        )
        p.check(
            (r["stage"] < len(press.PHASES)).all()
            and (r["choice"] < 24).all()
            and r["arm"].shape == (length, 19),
            "Arm trace",
        )
        p.check(
            r["scan"][0] == r["attempt"][0] == 0
            and r["attempt"][-1] < length
            and (np.diff(r["attempt"]) > 0).all(),
            "Scans",
        )
        np.testing.assert_array_equal(
            r["scan"], r["attempt"][:1] if name == "initial" else r["attempt"]
        )
        np.testing.assert_array_equal(r["choice"][r["attempt"]], r["move"])
        np.testing.assert_array_equal(r["arm"][0], r["initial"][:19])
        p.check(
            r["rgb"].shape == (reads, 32)
            and r["votes"].shape == (reads, 24)
            and r["evidence"].shape == r["target"].shape == (moves, 24),
            "Votes",
        )
        bits = lights_fit.switches(r["end"])[0]
        np.testing.assert_array_equal(
            bits, r["after"][-1] if r["count"] else lights_fit.switches(r["initial"])[0]
        )
        p.check(
            r["solved"] == np.array_equal(bits, r["goal"])
            and np.all(np.diff(r["when"]) > 0)
            and np.all((r["when"] > 0) & (r["when"] <= length)),
            "Changes",
        )
        if r["solved"]:
            p.check(r["when"][-1] == length, "First hit")
        p.check(not (r["after"][:-1] == r["goal"]).all(1).any(), "Late stop")


def receipt(d, f, key):
    return dict(
        protocol=p.digest(LOCK), data=p.digest(f), starts=trial.identities(d), key=list(key)
    )


def read(*key):
    f, h, _, _ = paths(*key)
    with np.load(f, allow_pickle=False) as pack:
        d = dict(pack)
    p.check(json.loads(h.read_text()) == receipt(d, f, key), "Wrong rollout")
    validate(d, *key)
    return d


def stamp(d, h, proposals=False):
    core = dict(
        receipt=p.digest(h),
        length=int(d["length"].sum()),
        actions=p.key(d["actions"]),
        observations=p.key(d["goal_image"], d["rgb"], d["arm"]),
        solved=int(d["solved"].sum()),
    )
    return (
        dict(core, chosen=p.key(d["evidence"], d["target"], d["choice"]))
        if proposals
        else dict(core, end=p.key(d["end"]))
    )


def run_one(job):
    op, *key = job
    name, g, t = key
    f, h, a, r = paths(*key)
    if h.exists():
        d = read(*key)
    else:
        p.check(op == "run", "Missing rollout")
        d = pack([episode(*key, i) for i in range(PER)])
        validate(d, *key)
        f.parent.mkdir(exist_ok=True, parents=True)
        tmp = f.with_suffix(".part")
        with tmp.open("wb") as io:
            np.savez_compressed(io, **d)
        tmp.replace(f)
        emit(h, receipt(d, f, key))
    if op == "replay":
        for i, record in enumerate(unpack(d)):
            raw = episode(*key, i, tape=record)
            for k, v in raw.items():
                np.testing.assert_array_equal(v, record[k], err_msg=k)
        emit(a, stamp(d, h))
    if op == "proposals":
        for record in unpack(d):
            reconstruct(name, record)
        emit(r, stamp(d, h, True))
    return (
        *key,
        int(d["solved"].sum()),
        int(d["length"].sum()),
        int(d["branches"].sum()),
        int(d["rejected"].sum()),
    )


def pilot():
    for name in press.METHODS:
        row = episode(name, 42, 2, 5, split="development")
        replay = episode(name, 42, 2, 5, tape=row, split="development")
        for k, v in replay.items():
            np.testing.assert_array_equal(row[k], v, err_msg=k)
        print(name, row["solved"], row["length"], row["views"], reconstruct(name, row), flush=True)


def main(op, workers):
    torch.set_num_threads(1)
    if op == "pilot":
        return pilot()
    if op == "lock":
        p.check(not ROOT.exists(), "Runs already available")
        with LOCK.open("x") as f:
            json.dump(design(), f, indent=2)
            f.write("\n")
        print(verify())
        return
    verify()
    if op != "replay":
        p.check(p.digest(kinetic.SYSTEM) == kinetic.SHA, "Motor file")
    work = [(op, name, g, t) for t in range(1, 6) for g in p.GROUPS for name in press.METHODS]
    start = time.monotonic()
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for n, v in enumerate(pool.imap_unordered(run_one, work), 1):
            print(f"{n}/{len(work)}", op, *v, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("op", choices=("pilot", "lock", "run", "replay", "proposals"))
    q.add_argument("--workers", type=int, default=1)
    args = q.parse_args()
    main(args.op, args.workers)
