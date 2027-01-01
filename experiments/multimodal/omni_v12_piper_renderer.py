"""Pair public MuJoCo resets by state, and give all actors the same initial RGB.
The physics check belongs only to the evaluator. Renderer repeatability is
audited before using the common observation.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from . import omni_v12_piper_predict as policy_module
from .omni_v12_piper_grid import digest, key, read, save
from .omni_v12_piper_phase import step
from .omni_v12_piper_retail import build


def rollout(env, limit, seed, policy, variant, pair):
    obs = env.reset("research", seed)
    x = obs.cameras["front"].rgb.copy()
    d = env._bundle.data
    state = key(np.r_[d.qpos, d.qvel])
    if not pair:
        pair.update(state=state, rgb=x.copy())
    assert state == pair["state"]
    mismatch = abs(x.astype(np.int16) - pair["rgb"])
    assert mismatch.max() <= 2 and np.count_nonzero(mismatch) < 1000 and np.count_nonzero(mismatch > 1) <= 20
    x = pair["rgb"]
    tic = time.perf_counter()
    if variant == "teacher":
        from policies.qwen_pickbin import build_policy

        teacher = build_policy(env.task_info())
        teacher.reset(env.task_info())
        border = None
    else:
        plan = policy.act(x, variant)
        border = int((abs(x[-1].astype(np.int16) - policy.bg[-1]) > 18).any())
        assert np.isfinite(plan).all() and plan.shape[1] == 14
    ms = 1000 * (time.perf_counter() - tic)
    for t in range(limit):
        action = teacher.act(obs) if variant == "teacher" else step(plan[t], t == len(plan) - 1)
        obs, done = env.step(action)
        if done:
            break
    if variant == "teacher":
        teacher.close()
    grade = env.grade()
    return dict(
        input=key(x),
        physics=state,
        max_diff=int(mismatch.max()),
        diff2=int(np.count_nonzero(mismatch > 1)),
        mismatches=int(np.count_nonzero(mismatch)),
        success=bool(grade.success),
        safe=bool(grade.safety_passed),
        steps=t + 1,
        planning_ms=ms,
        border=border,
    )


def run(a):
    cfg = read(a.out / "layout.json")
    policy = policy_module.Predict(a.out)
    checks = policy.checks
    settings = dict(
        source=digest(Path(__file__)),
        policy=digest(Path(policy_module.__file__)),
        split=digest(a.out / "layout.json"),
        replay=checks,
        primary="joint minus nearest, by familiar and unseen product",
        forecast=policy.proof,
        partition=a.split,
        arms=a.arms,
    )
    dest = a.out / ("paired_" + a.split)
    dest.mkdir(exist_ok=True)
    original = dest / f"plan_{a.case}.json"
    if original.exists():
        assert read(original) == dict(
            settings, source=digest(Path(__file__).with_name("omni_v12_piper_confirmation.py"))
        )
    settings["amendment"] = (
        "Repeated resets for seed 530903 had a two-level difference in a few channels. Require at most 20 such channels per frame. Identical state and shared RGB still required."
    )
    lock = dest / f"render_{a.case}.json"
    if lock.exists():
        assert read(lock) == settings
    else:
        save(lock, settings)
    print("locked", len(checks), a.case)
    env, limit = build(a.task, cfg)
    try:
        for c in cfg["rows"]:
            if c["partition"] != a.split or (c["object_number"] - 1) % 6 != a.case:
                continue
            seed = c["seed"]
            f = dest / f"layout_{seed}.json"
            if f.exists():
                assert read(f)["plan"] in {digest(lock), digest(original) if original.exists() else ""}
                continue
            pair = {}
            scores = {v: rollout(env, limit, seed, policy, v, pair) for v in a.arms}
            assert len(set(r["input"] for r in scores.values())) == 1
            save(f, dict(seed=seed, case=a.case, plan=digest(lock), results=scores))
            print(seed, [(k, int(r["success"]), int(r["safe"])) for k, r in scores.items()])
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case", type=int, required=True)
    p.add_argument("--split", choices=["test", "unseen"], required=True)
    p.add_argument("--arms", nargs="+", default=["teacher", "nearest", "phase", "demo", "joint", "combine"])
    run(p.parse_args())
