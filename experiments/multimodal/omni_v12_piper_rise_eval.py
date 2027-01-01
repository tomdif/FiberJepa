"""Predeclared synthetic placement replication in the public PiPER simulator."""

import argparse
import time
from pathlib import Path

import numpy as np

from . import omni_v12_piper_rapid as predictor
from .omni_v12_piper_fork_eval import design, environment
from .omni_v12_piper_grid import digest, key, read, save
from .omni_v12_piper_phase import step
from .omni_v12_piper_rich import design as original


def evaluate(env, limit, seed, policy, kind, shared):
    obs = env.reset("research", seed)
    x = obs.cameras["front"].rgb.copy()
    d = env._bundle.data
    state = key(np.r_[d.qpos, d.qvel])
    if not shared:
        shared.update(state=state, rgb=x.copy())
    assert state == shared["state"]
    err = abs(x.astype(np.int16) - shared["rgb"])
    assert err.max() <= 2 and np.count_nonzero(err > 1) <= 20 and np.count_nonzero(err) < 1000
    x = shared["rgb"]
    wrists = np.stack([obs.cameras[k].rgb[::4, ::4].copy() for k in ["left_wrist", "right_wrist"]])
    if "wrist" not in shared:
        shared["wrist"] = wrists
    dev = abs(wrists.astype(np.int16) - shared["wrist"])
    assert dev.max() <= 3 and np.sum(dev > 1) < 32
    policy.wrist = shared["wrist"]
    policy.rgb = x
    tic = time.perf_counter()
    if kind == "teacher":
        from policies.qwen_pickbin import build_policy

        teacher = build_policy(env.task_info())
        teacher.reset(env.task_info())
        detail = None
    else:
        forecast = policy.forecast(x)
        if kind == "front":
            plan, detail = predictor.Bounded.choose(policy, forecast, kind)
        else:
            plan, detail = policy.choose(forecast, kind)
        assert np.isfinite(plan).all() and plan.shape[1] == 14 and len(plan) < limit
        detail.update(plan=key(plan), length=len(plan))
    ms = 1000 * (time.perf_counter() - tic)
    if kind == "blend":
        np.testing.assert_array_equal(plan, policy.act(x, "blend"))
    path = []

    def report(t):
        m = env._bundle

        def vec(j):
            return m.data.qpos[j : j + 7].tolist()

        path.append([t, vec(m.item_qadr), vec(m.bin_qadr)])

    if kind != "teacher":
        report(-1)
    for t in range(limit):
        action = teacher.act(obs) if kind == "teacher" else step(plan[t], t == len(plan) - 1)
        obs, done = env.step(action)
        if kind != "teacher" and (done or t % 25 == 0 or t in detail["anchors"]):
            report(t)
        if done:
            break
    if kind == "teacher":
        teacher.close()
    grade = env.grade()
    return dict(
        input=key(x),
        wrist=key(shared["wrist"]),
        wrist_delta=int(dev.max()),
        physics=state,
        max_diff=int(err.max()),
        diff2=int(np.count_nonzero(err > 1)),
        mismatches=int(np.count_nonzero(err)),
        choice=detail,
        path=path,
        success=bool(grade.success),
        events=list(grade.safety_violations),
        metrics=grade.metrics,
        reason=grade.failure_reason,
        safe=bool(grade.safety_passed),
        steps=t + 1,
        planning_ms=ms,
    )


def run(a):
    assert read(a.out / "layout.json") == original(a.task)
    cfg = design(a.task, 18190000)
    policy = predictor.Rapid(a.out)
    arms = ["front", "both", "above", "teacher"]
    dest = a.out / "rise/evaluation"
    dest.mkdir(exist_ok=True, parents=True)
    spec = dict(
        cfg=cfg,
        arms=arms,
        proof=policy.proof,
        source=digest(Path(__file__)),
        model=digest(Path(predictor.__file__)),
        train=digest(a.out / "layout.json"),
        primary="Primary comparison on new placements of training-excluded products. Slightly higher grasp versus standard governed two-view correction. Secondary governed front alone and RGB-D reference.",
        govern=digest(Path(__file__).with_name("omni_v12_piper_govern.py")),
        correction=digest(Path(__file__).with_name("omni_v12_piper_parallax.py")),
        shared=digest(Path(__file__).with_name("omni_v12_piper_fork_eval.py")),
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
