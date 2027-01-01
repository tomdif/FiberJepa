"""Pair public MuJoCo resets by state, and give all actors the same initial RGB.
The physics check belongs only to the evaluator. Renderer repeatability is
audited before using the common observation.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from . import omni_v12_piper_prospective as policy_module
from .omni_v12_piper_grid import digest, key, read, save
from .omni_v12_piper_phase import anchors, step
from .omni_v12_piper_rich import build


def carry(plan, variant):
    """MuJoCo experiment only. Shift the middle of the swing and keep the
    grasp, starting posture and end posture. Smoothly enter and leave the
    offset, stretching the affected intervals for gradual changes."""
    if variant == "blend":
        return plan.copy()
    amp, roll, early = {
        "raise": (0.11, 0.0, False),
        "level": (0.13, 1.0, False),
        "high": (0.20, 0.6, False),
        "swing": (0.16, 0.0, True),
    }[variant]
    _, grip, closed, opened, release, finish = anchors(plan)
    side = 7 * int(np.ptp(plan[:, 13]) > np.ptp(plan[:, 6]))
    ma = 130
    left = closed
    right = opened - ma if early else release + 8
    if right < left + ma or right + ma > finish:
        return plan.copy()
    k = np.arange(len(plan))
    r = np.minimum((k - left) / ma, (right + ma - k) / ma).clip(0.0, 1.0)
    offset = amp * (r * r * (3 - 2 * r))
    t = plan.copy()
    t[:, side + 1] -= offset
    t[:, side + 4] += roll * offset
    # Keep the existing order and slow only the ramps where the offset changes.
    use = abs(np.diff(offset)) > 1e-8
    if len(plan) + int(use.sum()) >= 3490:
        return plan.copy()
    step = np.cumsum(np.r_[0, 1 + use.astype(int)])
    out = np.empty((step[-1] + 1, 14))
    out[step] = t
    out[step[:-1][use] + 1] = 0.5 * (t[1:] + t[:-1])[use]
    return out


def rollout(env, limit, seed, policy, variant, pair):
    obs = env.reset("research", seed)
    x = obs.cameras["front"].rgb.copy()
    d = env._bundle.data
    state = key(np.r_[d.qpos, d.qvel])
    if not pair:
        pair.update(state=state, rgb=x.copy())
    assert state == pair["state"]
    mismatch = abs(x.astype(np.int16) - pair["rgb"])
    assert mismatch.max() <= 2 and np.count_nonzero(mismatch > 1) <= 20 and np.count_nonzero(mismatch) < 1000
    x = pair["rgb"]
    tic = time.perf_counter()
    if variant == "teacher":
        from policies.qwen_pickbin import build_policy

        teacher = build_policy(env.task_info())
        teacher.reset(env.task_info())
        border = None
    else:
        plan = carry(policy.act(x, "blend"), variant)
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
        events=list(grade.safety_violations),
        metrics=grade.metrics,
        reason=grade.failure_reason,
        safe=bool(grade.safety_passed),
        steps=t + 1,
        planning_ms=ms,
        border=border,
    )


def run(a):
    cfg = read(a.out / "layout.json")
    policy = policy_module.Wrist(a.out)
    checks = policy.checks
    settings = dict(
        source=digest(Path(__file__)),
        policy=digest(Path(policy_module.__file__)),
        split=digest(a.out / "layout.json"),
        replay=checks,
        primary="Development screen only. Bin motion and placement after a change to the transport arc.",
        forecast=policy.proof,
        partition=a.split,
        arms=a.arms,
    )
    dest = a.out / ("clearance_" + a.split)
    dest.mkdir(exist_ok=True)
    lock = dest / f"plan_{a.case}.json"
    if lock.exists():
        assert read(lock) == settings
    else:
        save(lock, settings)
    print("locked", len(checks), a.case)
    env, limit = build(a.task, cfg)
    try:
        for c in cfg["rows"]:
            if c["partition"] != a.split or (c["seed"] + c["source_case"]) % 12 != a.case:
                continue
            seed = c["seed"]
            f = dest / f"layout_{seed}.json"
            if f.exists():
                assert read(f)["plan"] == digest(lock)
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
    p.add_argument("--arms", nargs="+", default=["blend", "raise", "high", "level", "swing"])
    run(p.parse_args())
