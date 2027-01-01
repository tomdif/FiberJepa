"""PiPER simulation only. Vary inertia and time under load with unchanged path.
Compare a common learned selector on the previous servo development layouts.
Use only equal or slower commands in every interval.
"""

import argparse
from pathlib import Path

import numpy as np

from . import omni_v12_piper_fork as predictor
from .omni_v12_piper_fork_eval import design, environment, evaluate
from .omni_v12_piper_grid import digest, key, read, save
from .omni_v12_piper_phase import anchors
from .omni_v12_piper_rich import design as original


def retime(u, mode, limit=3500):
    _, grip, close, opening, released, last = anchors(u)
    if mode == "select":
        return u.copy()
    if mode in {"pinch", "loosen", "rest"}:
        t, n = {"pinch": (close, 65), "loosen": (released, 80), "rest": (opening, 60)}[mode]
        n = min(n, limit - len(u) - 1)
        x = np.concatenate([u[:t], np.repeat(u[t : t + 1], n, 0), u[t:]])
    else:
        left, right, excess = {
            "lift": (close, min(opening, close + 210), 170),
            "gentle": (close, opening, 350),
            "land": (max(close, opening - 220), opening, 165),
        }[mode]
        extra = min(excess, limit - len(u) - 1)
        k = np.arange(right - left + 1)
        # Linear interpolation between waypoints at a reduced command speed.
        t = np.linspace(0, right - left, len(k) + extra)
        region = np.stack([np.interp(t, k, z) for z in u[left : right + 1].T], 1)
        x = np.concatenate([u[:left], region, u[right + 1 :]])
    assert np.array_equal(x[: close + 1], u[: close + 1]) and np.array_equal(x[-1], u[-1])
    assert (np.max(abs(np.diff(x, axis=0)), axis=0) <= np.max(abs(np.diff(u, axis=0)), axis=0) + 1.0e-8).all()
    assert len(u) <= len(x) < limit
    return x


class Timing(predictor.Fork):
    def choose(self, state, variant):
        u, detail = super().choose(state, "select")
        x = retime(u, variant)
        close = int(anchors(u)[2])
        detail.update(identity=key(u), grip=key(u[: close + 1]), extra=len(x) - len(u))
        return x, detail


def run(a):
    assert read(a.out / "layout.json") == original(a.task)
    cfg = design(a.task, 12760000)
    policy = Timing(a.out)
    arms = ["select", "pinch", "lift", "gentle", "land", "rest", "loosen"]
    dest = a.out / "timing"
    dest.mkdir(exist_ok=True)
    spec = dict(
        cfg=cfg,
        arms=arms,
        proof=policy.proof,
        source=digest(Path(__file__)),
        model=digest(Path(predictor.__file__)),
        train=digest(a.out / "layout.json"),
        shared=digest(Path(__file__).with_name("omni_v12_piper_fork_eval.py")),
        primary="Development on 108 unseen-product servo layouts. Timing interventions after the commanded grip. Measure lift, safety and final placement.",
    )
    lock = dest / "plan.json"
    if lock.exists():
        assert spec == read(lock)
    else:
        assert a.case < 0
        save(lock, spec)
    if a.case < 0:
        return
    env, limit = environment(a.task, cfg)
    try:
        for c in sorted(cfg["rows"], key=lambda v: v["partition"], reverse=True):
            if c["partition"] != "unseen":
                continue
            seed = c["seed"]
            if (seed + c["source_case"]) % 12 != a.case:
                continue
            f = dest / f"layout_{seed}.json"
            if f.exists():
                assert read(f)["plan"] == digest(lock)
                continue
            shared = {}
            scores = {k: evaluate(env, limit, seed, policy, k, shared) for k in arms}
            save(f, dict(seed=seed, case=a.case, plan=digest(lock), results=scores))
            print(seed, [(k, int(r["success"]), int(r["safe"])) for k, r in scores.items()], flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--case", type=int, choices=range(-1, 12), required=True)
    run(p.parse_args())
