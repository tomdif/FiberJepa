"""Predeclared synthetic placement replication in the public PiPER simulator."""

import argparse
import time
from pathlib import Path

import numpy as np

from . import omni_v12_piper_servo as predictor
from .omni_v12_piper_fork_eval import design, environment, evaluate
from .omni_v12_piper_grid import digest, key, read, save
from .omni_v12_piper_phase import step
from .omni_v12_piper_rich import design as original


def feedback(env, limit, seed, policy, kind, shared):
    if kind in ["teacher", "blend", "select"]:
        return evaluate(env, limit, seed, policy, kind, shared)
    obs = env.reset("research", seed)
    x = obs.cameras["front"].rgb.copy()
    d = env._bundle.data
    state = key(np.r_[d.qpos, d.qvel])
    assert state == shared["state"]
    err = abs(x.astype(np.int16) - shared["rgb"])
    assert err.max() <= 2 and np.count_nonzero(err > 1) <= 20 and np.count_nonzero(err) < 1000
    x = shared["rgb"]
    tick = time.perf_counter()
    plan, j, index, side = policy.take(x)
    ms = (time.perf_counter() - tick) * 1000
    info = dict(
        template=int(policy.ids[j]),
        clock=index,
        side=side,
        base=key(plan),
        length=len(plan),
        prefix=key(plan[:index]),
    )
    assert np.isfinite(plan).all() and len(plan) < limit
    for t in range(len(plan)):
        if t == index:
            live = obs.cameras[["left_wrist", "right_wrist"][side]].rgb[::4, ::4].copy()
            dm = env._bundle.data
            pose = key(np.r_[dm.qpos, dm.qvel])
            if "wrist" not in shared:
                shared.update(wrist=live.copy(), pose=pose)
            assert pose == shared["pose"]
            delta = abs(live.astype(np.int16) - shared["wrist"])
            assert delta.max() <= 3 and np.count_nonzero(delta > 1) < 20
            tick = time.perf_counter()
            feat = predictor.field(policy.demo[j], shared["wrist"])
            correction = feat @ policy.mapper["shuffle" if kind == "shuffle" else "actual"]
            if kind != "single":
                revised = predictor.adjust(plan, index, correction, 0.86, limit)
            else:
                revised = plan
            ms += 1000 * (time.perf_counter() - tick)
            info.update(
                observation=key(shared["wrist"]),
                pose=pose,
                prefix_delta=int(delta.max()),
                deviation=float(abs(revised - plan).max()),
                prefix_after=key(revised[:index]),
            )
            # For the single donor, dtype can differ after arithmetic. Compare values, too.
            assert np.array_equal(plan[:index], revised[:index])
            plan = revised
        obs, done = env.step(step(plan[t], t == len(plan) - 1))
        if done:
            break
    grade = env.grade()
    info["plan"] = key(plan)
    return dict(
        input=key(x),
        physics=state,
        max_diff=int(err.max()),
        diff2=int(np.count_nonzero(err > 1)),
        mismatches=int(np.count_nonzero(err)),
        choice=info,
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
    cfg = design(a.task, 12760000)
    policy = predictor.Servo(a.out)
    arms = ["blend", "single", "servo", "shuffle", "select", "teacher"]
    dest = a.out / "servo/evaluation"
    dest.mkdir(exist_ok=True)
    spec = dict(
        cfg=cfg,
        arms=arms,
        proof=policy.proof,
        source=digest(Path(__file__)),
        model=digest(Path(predictor.__file__)),
        train=digest(a.out / "layout.json"),
        shared=digest(Path(__file__).with_name("omni_v12_piper_fork_eval.py")),
        primary="Servo versus single on 108 placements from nine products absent in training. Common prefix, same frame, same clock. Compare shuffled corrections, blend, select and teacher. Familiar products are secondary.",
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
            scores = {k: feedback(env, limit, seed, policy, k, shared) for k in arms}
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
