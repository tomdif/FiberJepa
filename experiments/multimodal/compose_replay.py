"""Verify every saved two-cue program in an unmodified TwoRoom environment."""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import compose_eval as ev
from .download import digest
from .robot_data import ensure, store

world = ev.world
ROOT = world.ROOT / "replay"


def ideal(w, u):
    """Single precision iteration explicitly matches the eight position updates."""
    state = np.broadcast_to(w["start"], u.shape).copy()
    out = []
    for _ in range(world.LENGTH):
        state = state + u * 5.0
        out.append(state)
    return np.stack(out, -2)


def expected(w, d):
    return w["start"].astype(float) + world.UNIT * (
        w["commands"].astype(float).mean(1) + world.OFFSET * ev.AXES[d["word"] % 4].astype(float)
    )


def audit(w, d, traces):
    total = 0
    dev = 0.0
    for shift in world.SHIFTS:
        a = traces[shift]
        b = ideal(w, d[shift])
        delta = float(np.abs(a - b).max())
        dev = max(dev, delta)
        ensure(a.shape == b.shape and np.isfinite(a).all() and delta < 0.00018, "Motion mismatch")
        total += a.size // 2
    return dict(steps=total, max_deviation=dev)


def execute(env, w, u):
    trace = []
    for i in range(len(u)):
        world.reset(env, w, i)
        history = []
        for _ in range(world.LENGTH):
            _, _, terminal, trunc, meta = env.step(u[i].copy())
            ensure(not (terminal or trunc), "Early episode end")
            history.append(meta["proprio"].copy())
        trace.append(np.stack(history))
    return np.stack(trace)


def inspect(name, w, d):
    dest = ROOT / (name + ".npz")
    with np.load(dest, allow_pickle=False) as f:
        results = dict(f)
    record = metadata(name, w, d, results, dest)
    ensure(json.loads(dest.with_suffix(".json").read_text()) == record, "Bad execution report")
    return results, record


def metadata(name, w, d, demo, dest):
    return dict(
        code=digest(__file__),
        spec=digest(ev.LOCK),
        inputs=digest(ev.OUT / (name + ".npz")),
        outputs=digest(dest),
        **audit(w, d, demo),
    )


def run(name):
    from stable_worldmodel.envs.two_room import env as core

    ev.seal()
    ensure(
        digest(core.__file__)
        == json.loads(world.BANK.with_suffix(".json").read_text())["environment"],
        "Different simulator",
    )
    w = world.read()
    d = ev.load(name, w)
    env = world.environment()
    demo = {}
    for shift in world.SHIFTS:
        results = []
        for i, u in enumerate(d[shift]):
            q = execute(env, w, u)
            np.testing.assert_allclose(q, ideal(w, u), atol=0.00018, rtol=0)
            results.append(q)
            print(name, shift, i + 1, len(u), flush=True)
        demo[shift] = np.stack(results)
    dest = ROOT / (name + ".npz")
    store(dest, **demo)
    dest.with_suffix(".json").write_text(
        json.dumps(metadata(name, w, d, demo, dest), indent=2) + "\n"
    )
    print(inspect(name, w, d)[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=ev.data.NAMES)
    run(p.parse_args().name)
