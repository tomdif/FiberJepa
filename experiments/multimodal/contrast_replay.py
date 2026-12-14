"""Run all registered appearance controls in the simulator and retain coordinates."""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import compose_replay as prior
from . import contrast_eval as ev
from .download import digest
from .robot_data import ensure, store

world = ev.world
ROOT = ev.ROOT / "replay"


def inputs(d, shift):
    return d[shift + "_actions"][[ev.METHODS.index(m) for m in ev.REPLAY]]


def receipt(name, w, d, traces, dest):
    total = 0
    error = 0.0
    for k in world.SHIFTS:
        a = traces[k]
        expected = prior.ideal(w, inputs(d, k))
        np.testing.assert_array_equal(a, expected)
        total += a.size // 2
        error = max(error, float(np.abs(a - expected).max()))
    return dict(
        steps=total,
        maximum=error,
        code=digest(__file__),
        runner=digest(prior.__file__),
        program=digest(ev.OUT / (name + ".npz")),
        lock=digest(ev.LOCK),
        file=digest(dest),
    )


def inspect(name, w, d):
    dest = ROOT / (name + ".npz")
    with np.load(dest, allow_pickle=False) as f:
        data = dict(f)
    r = receipt(name, w, d, data, dest)
    ensure(r == json.loads(dest.with_suffix(".json").read_text()), "Invalid runs")
    return data, r


def run(name):
    from stable_worldmodel.envs.two_room import env as core

    ev.seal()
    ensure(
        digest(core.__file__)
        == json.loads(world.BANK.with_suffix(".json").read_text())["environment"],
        "New environment",
    )
    w = world.read()
    d = ev.load(name, w)
    env = world.base.environment()
    traces = {}
    for k in world.SHIFTS:
        rows = []
        for m, v in zip(ev.REPLAY, inputs(d, k), strict=True):
            t = prior.execute(env, w, v)
            np.testing.assert_array_equal(t, prior.ideal(w, v))
            rows.append(t)
            print(name, k, m, len(t), flush=True)
        traces[k] = np.stack(rows)
    dest = ROOT / (name + ".npz")
    store(dest, **traces)
    dest.with_suffix(".json").write_text(
        json.dumps(receipt(name, w, d, traces, dest), indent=2) + "\n"
    )
    print(inspect(name, w, d)[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=ev.ev.data.NAMES)
    run(p.parse_args().name)
