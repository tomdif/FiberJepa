"""Fresh switch tests with fixed or recombined light patterns and full substeps on replay."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

import numpy as np
import torch

from fiberjepa import switches

from . import (
    distance,
    lights_fit,
    press,
    reference,
    trial,
)
from . import press_force as force
from . import press_limit as limit
from . import press_study as src
from . import protocol as p

LOCK = reference.DIR / "contact_switch.json"
ROOT = p.ROOT / "contact_switch"
KINDS = ("official", "random")
METHODS = ("carry", "linear", *limit.METHODS)
COSTS = (6, 8, 12, 16, 24)
SALT = 69663109
EARLY = 38020104
ORIGINAL = src.driver


def seed(g, t, i, split="evaluation"):
    p.check(g in p.GROUPS and 1 <= t <= 5 and 0 <= i < 10 and split == "evaluation", "Unknown key")
    return int(np.random.SeedSequence([SALT, g, t, i]).generate_state(1)[0])


def task(number, t):
    """Only the evaluator knows the wiring used to specify the minimum distance."""
    rng = np.random.default_rng([EARLY, number, t])
    x = rng.integers(2, size=24, dtype=np.int64)
    bits = np.zeros(24, bool)
    bits[rng.choice(24, COSTS[t - 1], replace=False)] = True
    y = x ^ switches.parity(bits, distance.oracle()).astype(np.int64)
    return dict(task_name="recombined", init_button_states=x, goal_button_states=y)


def spec():
    keys = [(g, t, i) for t in range(1, 6) for g in p.GROUPS for i in range(10)]
    numbers = [seed(*key, "evaluation") for key in keys]
    old = {
        p.seed_for(*key, sp) for sp in ("evaluation", "development", "replication") for key in keys
    }
    p.check(
        len(set(numbers)) == 400 and not old.intersection(numbers), "Unseen arm resets required"
    )
    pairs = [task(n, t) for n, (_, t, _) in zip(numbers, keys, strict=True)]
    ids = [p.key(d["init_button_states"], d["goal_button_states"]) for d in pairs]
    p.check(len(set(ids)) == 400, "Duplicate pattern")
    return dict(
        parent=src.verify(),
        driver=p.digest(__file__),
        measurement=p.digest(force.__file__),
        method=p.digest(limit.__file__),
        tasks=list(KINDS),
        methods=list(METHODS),
        sizes=list(COSTS),
        salt=SALT,
        seed=p.key(np.asarray(numbers, "<u4")),
        patterns=p.key(np.array(ids, dtype="S64")),
        primary=["random", "brisk", "carry", "success_points", "peak_n", "commands"],
    )


def verify():
    p.check(spec() == json.loads(LOCK.read_text()), "Changed settings")
    return p.digest(LOCK)


@lru_cache
def model():
    return press.system()


@lru_cache
def actor(method):
    if method in limit.METHODS:
        return limit.Limited(None if limit.METHODS[method][1] else model(), method)
    return ORIGINAL(method)


def paths(kind, m, g, t):
    f = ROOT / kind / m / f"{g}_{t}"
    return tuple(f.with_suffix(s) for s in (".npz", ".json", ".force.npz", ".replay", ".proposals"))


@contextmanager
def settings():
    with (
        patch.object(p, "seed_for", seed),
        patch.object(src, "driver", actor),
        patch.object(press, "METHODS", METHODS),
    ):
        yield


def execute(kind, m, g, t, i, *, tape=None, development=False):
    env, lens = src.fixture()
    n = p.seed_for(g, t, i, "development" if development else "evaluation")
    variant = task(n, t)
    base = env.reset

    def change(**kw):
        if kind == "random":
            options = kw["options"].copy()
            p.check(options.pop("task_id") == t, "Wrong task")
            options["task_info"] = variant
            kw["options"] = options
        return base(**kw)

    def run():
        with patch.object(env, "reset", change):
            return src.episode(
                m, g, t, i, tape=tape, split="development" if development else "evaluation"
            )

    if tape is None:
        d = run()
        validate_task(d, kind, t)
        return d
    with force.sample(env) as steps:
        d = run()
    for k, v in d.items():
        np.testing.assert_array_equal(v, tape[k], err_msg=k)
    data = np.stack(steps)
    p.check(data.shape == (d["length"], force.STEPS), "Missing substep")
    force.summarize(data, d["when"])
    return data


def validate_task(d, kind, t):
    x = lights_fit.switches(d["initial"])[0]
    y = d["goal"]
    if kind == "random":
        expected = task(int(d["seed"]), t)
        np.testing.assert_array_equal(expected["init_button_states"], x)
        np.testing.assert_array_equal(expected["goal_button_states"], y)
    actual = switches.parity(
        x.astype(bool) ^ y.astype(bool), switches.binary_inverse(distance.oracle())
    )
    p.check(int(actual.sum()) == COSTS[t - 1], "Wrong minimum")


def receipt(d, f, key):
    return dict(study=p.digest(LOCK), file=p.digest(f), starts=trial.identities(d), key=list(key))


def validate(d, key):
    kind, m, g, t = key
    p.check(kind in KINDS and m in METHODS, "Unknown branch")
    with settings():
        src.validate(d, m, g, t)
    for r in src.unpack(d):
        validate_task(r, kind, t)


def read(*key):
    f, h, *_ = paths(*key)
    with np.load(f, allow_pickle=False) as f0:
        d = dict(f0)
    p.check(receipt(d, f, key) == json.loads(h.read_text()), "Different trajectory")
    validate(d, key)
    return d


def save(f, **data):
    f.parent.mkdir(exist_ok=True, parents=True)
    tmp = f.with_suffix(".partial")
    with tmp.open("wb") as s:
        np.savez_compressed(s, **data)
    tmp.replace(f)


def work(job):
    op, *key = job
    kind, m, g, t = key
    f, h, a, r, j = paths(*key)
    if h.exists():
        d = read(*key)
    else:
        p.check(op == "run", "Missing execution")
        with settings():
            d = src.pack([execute(*key, i) for i in range(10)])
        validate(d, key)
        save(f, **d)
        src.emit(h, receipt(d, f, key))
    if op == "replay":
        with settings():
            rows = [execute(*key, i, tape=z) for i, z in enumerate(src.unpack(d))]
        save(a, force=np.concatenate(rows))
        src.emit(r, dict(src.stamp(d, h), force=p.digest(a)))
    elif op == "proposals":
        with settings():
            for z in src.unpack(d):
                src.reconstruct(m, z)
        src.emit(j, src.stamp(d, h, True))
    return (
        *key,
        int(d["solved"].sum()),
        int(d["length"].sum()),
        int(d["attempts"].sum() - d["count"].sum()),
    )


def pilot():
    for kind in KINDS:
        for m in ("carry", "brisk", "brisk_gain"):
            with patch.object(src, "driver", actor):
                row = execute(kind, m, 42, 1, 8, development=True)
                f = execute(kind, m, 42, 1, 8, tape=row, development=True)
                src.reconstruct(m, row)
            print(
                kind, m, row["solved"], row["length"], force.summarize(f, row["when"]), flush=True
            )


def main(op, workers, kinds):
    torch.set_num_threads(1)
    if op == "pilot":
        try:
            return pilot()
        finally:
            env, lens = src.fixture()
            lens.close()
            env.close()
            src.fixture.cache_clear()
    if op == "lock":
        p.check(not ROOT.exists(), "Trials underway")
        with LOCK.open("x") as f:
            json.dump(spec(), f, indent=2)
            f.write("\n")
        print(verify())
        return
    verify()
    if op != "replay":
        p.check(p.digest(press.kinetic.SYSTEM) == press.kinetic.SHA, "Wrong motor")
    jobs = [(op, k, m, g, t) for t in range(1, 6) for g in p.GROUPS for k in kinds for m in METHODS]
    start = time.monotonic()
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for n, item in enumerate(pool.imap_unordered(work, jobs), 1):
            print(f"{n}/{len(jobs)}", op, *item, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("op", choices=("pilot", "lock", "run", "replay", "proposals"))
    q.add_argument("--workers", type=int, default=1)
    q.add_argument("--kinds", choices=KINDS, nargs="+", default=KINDS)
    main(**vars(q.parse_args()))
