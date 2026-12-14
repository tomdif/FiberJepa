"""Test four ways to handle missing images on new 12- and 16-cube starts.

Each worker runs the published camera loop. The schedule and observer are
scoped to one episode. Actual object positions enter only the evaluator.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from . import kinetic, reference, seam_counts, seams, visual
from . import object_memory as om
from . import protocol as p
from . import seam_study as base
from . import visual_study as src

LOCK = reference.DIR / "memory.json"
ROOT = p.ROOT / "memory"
SALTS = {12: 164990389, 16: 26950733}
WAYS = {
    f"{k}{period}": (period, k)
    for period in (1, 4)
    for k in ("still", "full", "checked", "intent")
    if k != "intent" or period == 4
}
EXTRA = ("intent", "prior", "miss_count")
ORIG_CHECK = base.check


def verify():
    p.check(json.loads(LOCK.read_text()) == spec(), "Changed experiment")
    return p.digest(LOCK)


def spec():
    previous = seam_counts.verify()
    seeds = {}
    for n, salt in SALTS.items():
        keys = [
            (g, t, i, src.sparse.SPLIT) for t in range(1, 6) for g in p.GROUPS for i in range(10)
        ]
        with patch.object(base, "SALT", seam_counts.SALTS[n]):
            old = {base.reset_seed(*k) for k in keys}
        with patch.object(base, "SALT", salt):
            desc = base.spec()
            fresh = {base.reset_seed(*k) for k in keys}
        p.check(len(fresh) == 400 and not old.intersection(fresh), "Repeated reset")
        seeds[str(n)] = dict(salt=salt, hash=desc["seed_hash"])
    path, log = om.file("full", 0)
    om.predictor("full", 0)
    return dict(
        previous=previous,
        code={f.__name__: p.digest(f.__file__) for f in (om, om.fit, om.coupling, om.attachment)},
        driver=p.digest(__file__),
        seeds=seeds,
        methods={k: list(v) for k, v in WAYS.items()},
        model=p.digest(path),
        trace=p.digest(log),
        motor=kinetic.SHA,
        primary=["full4", "checked4", "saved"],
        secondary=["full1", "still1", "success_points"],
    )


@contextmanager
def settings(n):
    with (
        patch.multiple(
            base,
            N=n,
            LOCK=LOCK,
            ROOT=ROOT / f"cube{n}",
            SALT=SALTS[n],
            ARMS={k: ("two", k) for k in WAYS},
            treatment=treatment,
            repeat=episode,
            check=check,
        ),
        patch.dict(src.FIELDS, {k: "reads" for k in EXTRA}),
        patch.object(src, "reconstruct", reconstruct),
    ):
        yield


@contextmanager
def treatment(method):
    p.check(method in WAYS, "Unknown treatment")
    with (
        patch.object(p, "seed_for", base.reset_seed),
        patch.object(src, "snapshot", return_value=None),
    ):
        yield "two"


def schedule(k, period):
    """The goal and first observation are always rendered."""
    return k < 0 or k % period == 0


def check(d, method, g, t):
    ORIG_CHECK(d, method, g, t)
    period, _ = WAYS[method]
    size = int(d["reads"].sum())
    p.check(
        d["intent"].shape == d["prior"].shape == (size, 4) and d["miss_count"].shape == (size,),
        "Wrong memory record",
    )
    v = src.cameras.SIDE
    black = src.hashes(np.zeros((4, v, v, 3), np.uint8))
    for x in src.unpack(d):
        mask = np.array([schedule(a, period) for a in range(len(x["scan"]))])
        a = x["rgb"]
        np.testing.assert_array_equal(a[:, 1::2], np.broadcast_to(black[1::2], a[:, 1::2].shape))
        np.testing.assert_array_equal(x["target_rgb"][1::2], black[1::2])
        np.testing.assert_array_equal((a != black).any((1, 2)), mask)
        p.check(
            not x["prior"][0].any()
            and x["miss_count"][0] == 0
            and (np.diff(x["miss_count"]) >= 0).all(),
            "Invalid history",
        )


def playback(n, images, tape, rule):
    q = seams.measure(images[0], n)
    np.testing.assert_array_equal((q[:, :3] - visual.ORIGIN) * 10, tape["issued_goal"])
    prev = j = None
    for k, (scan, frame) in enumerate(zip(tape["scan"], images[1:], strict=True)):
        prior = np.zeros(4)
        if k:
            j = int(tape["selected"][k - 1])
            samples = tape["arm"][tape["scan"][k - 1] : scan + 1]
            failed = tape["miss_count"][k] > tape["miss_count"][k - 1]
            prior = om.predict(rule, prev[j, :4], samples, tape["intent"][k - 1], failed)
        np.testing.assert_array_equal(prior, tape["prior"][k])
        prev = om.update(frame, n, prev, j, prior)
        np.testing.assert_array_equal(prev, tape["estimates"][k])


def episode(env, cam, mode, g, t, i, method, tape):
    n = base.N
    period, rule = WAYS[method]
    images = []
    index = -1
    observer = None

    def camera():
        nonlocal index
        render = schedule(index, period)
        index += 1
        side = src.cameras.SIDE
        frame = cam() if render else np.zeros((4, side, side, 3), np.uint8)
        if tape is not None:
            images.append(src.keep(frame, mode))
        return frame

    def factory(count, goal, *, coordinates=False):
        nonlocal observer
        p.check(not coordinates and count == n and mode == "two", "Two-view picture arms only")
        observer = om.Observer(n, goal, rule)
        return observer

    with patch.object(visual, "Visual", factory):
        d = src.episode(env, camera, mode, n, g, t, i, tape)
    if tape is None:
        d.update(
            intent=np.stack(observer.intent),
            prior=np.stack(observer.priors),
            miss_count=np.asarray(observer.miss_count),
        )
    else:
        playback(n, images, tape, rule)
        d.update({k: tape[k] for k in EXTRA})
    b = env.unwrapped
    d["sites"] = b._data.mocap_pos[b._cube_target_mocap_ids].copy()
    return d


def reconstruct(n, tape):
    policy = kinetic.Planner(n, visual.weights())
    k = 0
    for i, arm in enumerate(tape["arm"]):
        observe = k < len(tape["scan"]) and tape["scan"][k] == i
        p.check((policy.ctrl.stage == "observe") == observe, "Unexpected camera request")
        if observe:
            view = tape["estimates"][k]
            p.check(policy.ctrl.grasp_misses == tape["miss_count"][k], "Changed grasp signal")
        actions, choice, missed, _ = policy(visual.state(arm, view), tape["issued_goal"])
        np.testing.assert_array_equal(tape["chunks"][i], actions)
        if observe:
            np.testing.assert_array_equal(tape["intent"][k], om.intention(policy.ctrl))
            p.check(choice[0, 1] == tape["selected"][k], "Wrong cube")
            k += 1
    p.check(
        k == len(tape["scan"]) and missed[(tape["length"] - 1) % src.K] == tape["misses"],
        "Incomplete reconstruction",
    )


def worker(item):
    n, job = item
    torch.set_num_threads(1)
    with settings(n):
        return base.run_one(job)


def main(op, sizes, ways, workers):
    if op == "lock":
        p.check(not ROOT.exists(), "Already started")
        with LOCK.open("x") as f:
            json.dump(spec(), f, indent=2)
            f.write("\n")
        print(verify())
        return
    verify()
    for n in sizes:
        jobs = [(n, (op, m, g, t)) for g in p.GROUPS for t in range(1, 6) for m in ways]
        start = time.monotonic()
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            for j, result in enumerate(pool.imap_unordered(worker, jobs), 1):
                print(
                    f"{j}/{len(jobs)}",
                    op,
                    n,
                    *result,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("op", choices=("lock", "run", "replay"))
    q.add_argument("--sizes", nargs="+", type=int, choices=SALTS, default=tuple(SALTS))
    q.add_argument("--ways", nargs="+", choices=WAYS, default=tuple(WAYS))
    q.add_argument("--workers", type=int, default=1)
    main(**vars(q.parse_args()))
