"""RGB to closed-loop actions, with separate physics and policy replay."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import cameras, chunk, kinetic, sight, trial, visual
from . import chunk_study as sparse
from . import kinetic_study as base
from . import protocol as p

ROOT = p.ROOT / "cameras"
LOCK = Path("benchmarks/packing/cameras.json")
SIZES = (8, 12, 16)
MODES = ("pictures", "coordinates", "two")
K = chunk.SIZE
FIELDS = {
    "arm": "queries",
    "chunks": "queries",
    "scan": "reads",
    "estimates": "reads",
    "actual": "reads",
    "selected": "reads",
    "rgb": "reads",
    "actions": "length",
}


def spec():
    prior = base.design()
    p.check(prior["system"] == kinetic.SHA and prior["parent"] == sparse.verify(), "Parent changed")
    for k, v in prior["files"].items():
        p.check(p.digest(k) == v, "Source changed " + k)
    return dict(
        parent=p.digest(base.LOCK),
        files={
            Path(f).name: p.digest(f)
            for f in (__file__, cameras.__file__, sight.__file__, visual.__file__)
        },
        sizes=list(SIZES),
        modes=list(MODES),
        system=kinetic.SHA,
        angles=list(cameras.ANGLES),
        primary=["pictures", 16, "tasks2to5", "solved"],
    )


def verify():
    p.check(spec() == json.loads(LOCK.read_text()), "Different camera study")
    return p.digest(LOCK)


def keep(img, mode):
    if mode == "two":
        x = img.copy()
        x[[1, 3]] = 0
        return x
    return img


def hashes(z):
    return np.stack([np.frombuffer(bytes.fromhex(p.key(v)), dtype=np.uint8) for v in z])


def episode(env, cam, m, n, g, t, i, tape=None):
    seed = p.seed_for(g, t, i, sparse.SPLIT)
    x, goal, source = visual.acquire(env, cam, n, seed, t)
    init = x.copy()
    raw = keep(source, m)
    coords = m == "coordinates"
    if tape is None:
        actor = visual.Visual(n, goal.copy() if coords else raw, coordinates=coords)
        issued_goal = actor.goal.copy()
    else:
        issued_goal = tape["issued_goal"]
    inputs = []
    chunks = []
    issued = []
    observations = []
    selected = []
    missed = 0
    scans = set() if tape is None else set(tape["scan"].tolist())
    for k in range(0, p.CAP[n], K):
        ix = k // K
        arm = x[:19].copy()
        scan = actor.observe() if tape is None else ix in scans
        img = keep(cam(), m) if scan else None
        if tape is None:
            # No object states or numerical target read by the picture arms.
            actions, moves, misses, _ = actor(arm.copy(), img)
        else:
            actions = tape["chunks"][ix]
        inputs.append(arm)
        chunks.append(actions.copy())
        if scan:
            if tape is None:
                est = actor.memory
                which = moves[0, 1]
            else:
                est = tape["estimates"][len(observations)]
                which = tape["selected"][len(observations)]
            observations.append((ix, est.copy(), p.positions(x).copy(), hashes(img)))
            selected.append(which)
            if g == p.GROUPS[0] and i == 0 and tape is None:
                snapshot(m, n, t, len(observations), img)
        for a in actions:
            x, ok, stop = p.step(env, a.copy())
            issued.append(a)
            if stop:
                break
        missed = int(misses[(len(issued) - 1) % K]) if tape is None else tape["misses"]
        if stop:
            break
    p.check(stop and (ok or len(issued) == p.CAP[n]), "Unexpected termination")
    if g == p.GROUPS[0] and i == 0 and tape is None and not coords:
        snapshot(m, n, t, 0, raw)
    times, estimates, measured, rgb = [np.stack(v) for v in zip(*observations, strict=True)]
    return dict(
        seed=seed,
        initial=init,
        goal=goal,
        end=x,
        issued_goal=issued_goal,
        target_rgb=hashes(raw) if not coords else np.zeros((4, 32), np.uint8),
        arm=np.stack(inputs),
        chunks=np.stack(chunks),
        actions=np.stack(issued),
        length=len(issued),
        queries=len(inputs),
        solved=ok,
        misses=missed,
        reads=len(observations),
        scan=times,
        estimates=estimates,
        actual=measured,
        rgb=rgb,
        selected=np.asarray(selected),
    )


def snapshot(m, n, t, index, img):
    # Keep representative lossless RGB strips. All other images can be
    # regenerated from the exact saved controller-free command stream.
    if m != "pictures":
        return
    out = ROOT / f"cube{n}" / "frames" / f"task{t}"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{index:03}.png"), np.vstack(img)[:, :, ::-1])


def pack(rows):
    return {k: (np.concatenate if k in FIELDS else np.stack)([d[k] for d in rows]) for k in rows[0]}


def unpack(d):
    arrays = {k: trial.split_arrays(d, k, l) for k, l in FIELDS.items()}
    return [{k: (arrays[k] if k in arrays else col)[i] for k, col in d.items()} for i in range(10)]


def check(d, m, n, g, t):
    p.check(d["seed"].tolist() == [p.seed_for(g, t, i, sparse.SPLIT) for i in range(10)], "Reset")
    p.check(all(np.isfinite(x).all() for x in d.values()), "NaN or Inf")
    reads = int(d["reads"].sum())
    calls = int(d["queries"].sum())
    steps = int(d["length"].sum())
    p.check(
        d["goal"].shape == d["issued_goal"].shape == (10, n, 3)
        and d["initial"].shape == d["end"].shape == (10, 19 + 9 * n)
        and d["arm"].shape == (calls, 19)
        and d["chunks"].shape == (calls, K, 5)
        and d["actions"].shape == (steps, 5)
        and d["chunks"].dtype == d["actions"].dtype == np.float32
        and np.max(abs(d["chunks"])) <= 1
        and d["target_rgb"].shape == (10, 4, 32)
        and d["rgb"].shape == (reads, 4, 32)
        and d["rgb"].dtype == d["target_rgb"].dtype == np.uint8
        and d["estimates"].shape == (reads, n, 5)
        and d["actual"].shape == (reads, n, 3)
        and d["selected"].shape == d["scan"].shape == (reads,)
        and np.all((d["selected"] >= 0) & (d["selected"] < n))
        and np.all((d["length"] <= p.CAP[n]) & (d["length"] > 0))
        and np.all(d["solved"] | (d["length"] == p.CAP[n])),
        "Shape, action or horizon",
    )
    if m == "coordinates":
        np.testing.assert_array_equal(d["goal"], d["issued_goal"])
        p.check(not d["target_rgb"].any(), "Goal data in control")
    else:
        p.check(d["target_rgb"].any(axis=-1).all(), "Missing goal views")
    np.testing.assert_array_equal(d["queries"], (d["length"] + K - 1) // K)
    for row in unpack(d):
        np.testing.assert_array_equal(row["arm"][0], row["initial"][:19])
        np.testing.assert_array_equal(row["actual"][0], p.positions(row["initial"]))
        np.testing.assert_array_equal(row["actions"], row["chunks"].reshape(-1, 5)[: row["length"]])
        s = row["scan"]
        p.check(s[0] == 0 and (np.diff(s) > 0).all() and s[-1] < row["queries"], "Scan schedule")


def reconstruct(n, tape):
    """Check the decisions using only the optical estimates and arm samples."""
    policy = kinetic.Planner(n, visual.weights())
    view = None
    scans = tape["scan"]
    total = 0
    for i, arm in enumerate(tape["arm"]):
        expected = total < len(scans) and i == scans[total]
        p.check((policy.ctrl.stage == "observe") == expected, "Unexpected scan")
        if expected:
            view = tape["estimates"][total]
            total += 1
        actions, choice, counts, _ = policy(visual.state(arm, view), tape["issued_goal"])
        np.testing.assert_array_equal(actions, tape["chunks"][i])
        if expected:
            p.check(choice[0, 1] == tape["selected"][total - 1], "Different cube")
    p.check(
        total == len(scans) and counts[(tape["length"] - 1) % K] == tape["misses"], "Lost decision"
    )


def paths(m, n, g, t):
    file = ROOT / f"cube{n}" / m / f"{g}_{t}"
    return tuple(file.with_suffix(k) for k in (".npz", ".json", ".replay", ".reconstructed"))


def read(key):
    raw, h, _, _ = paths(*key)
    meta = json.loads(h.read_text())
    p.check(
        meta["key"] == list(key)
        and meta["lock"] == p.digest(LOCK)
        and meta["data"] == p.digest(raw),
        "Data drift",
    )
    with np.load(raw, allow_pickle=False) as f:
        d = dict(f)
    check(d, *key)
    p.check(meta["starts"] == trial.identities(d), "Identity")
    return d


def stamp(d, file):
    return dict(
        receipt=p.digest(file),
        actions=p.key(d["actions"]),
        images=p.key(d["rgb"], d["target_rgb"]),
        end=p.key(d["end"]),
        reads=int(d["reads"].sum()),
        steps=int(d["length"].sum()),
        solved=int(d["solved"].sum()),
    )


@lru_cache
def fixture(n):
    env = cameras.camera_env(n)
    p.reset(env, n, 42, 1)
    return env, cameras.Cameras(env)


def job(work):
    cv2.setNumThreads(1)
    op, m, n, g, t = work
    key = m, n, g, t
    raw, h, a, r = paths(*key)
    if h.exists():
        d = read(key)
    else:
        p.check(op == "run", "Missing run")
        env, cam = fixture(n)
        d = pack([episode(env, cam, *key, i) for i in range(10)])
        check(d, *key)
        raw.parent.mkdir(parents=True, exist_ok=True)
        tmp = raw.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **d)
        tmp.replace(raw)
        base.emit(
            h,
            dict(
                key=list(key), lock=p.digest(LOCK), data=p.digest(raw), starts=trial.identities(d)
            ),
        )
    if op == "replay":
        env, cam = fixture(n)
        fresh = pack([episode(env, cam, *key, i, tape) for i, tape in enumerate(unpack(d))])
        for k in fresh:
            np.testing.assert_array_equal(fresh[k], d[k], err_msg=k)
        base.emit(a, stamp(d, h))
    if op == "proposals":
        for tape in unpack(d):
            reconstruct(n, tape)
        base.emit(r, dict(stamp(d, h), plans=p.key(d["chunks"], d["estimates"], d["issued_goal"])))
    return (*key, int(d["solved"].sum()), int(d["length"].sum()), int(d["misses"].sum()))


def main(args):
    if args.op == "lock":
        p.check(not ROOT.exists(), "Already evaluated")
        with LOCK.open("x") as f:
            json.dump(spec(), f, indent=2)
            f.write("\n")
        print(verify())
        return
    verify()
    groups = p.GROUPS[:1] if args.op == "proposals" else p.GROUPS
    start = time.monotonic()
    jobs = [
        (args.op, m, n, g, t)
        for n in args.sizes
        for g in groups
        for t in range(1, 6)
        for m in args.modes
    ]
    p.check(len(jobs) == len(set(jobs)) and len(jobs) > 0, "Duplicate job")
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(job, jobs), 1):
            print(f"{i}/{len(jobs)}", args.op, *row, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("op", choices=("lock", "run", "replay", "proposals"))
    q.add_argument("--sizes", choices=SIZES, nargs="+", type=int, default=SIZES)
    q.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    q.add_argument("--workers", type=int, default=1)
    main(q.parse_args())
