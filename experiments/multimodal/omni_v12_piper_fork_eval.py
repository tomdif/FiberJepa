"""Predeclared synthetic placement replication in the public PiPER simulator."""

import argparse
import time
from pathlib import Path

import numpy as np

from . import omni_v12_piper_fork as predictor
from .omni_v12_piper_grid import digest, key, read, save
from .omni_v12_piper_phase import step
from .omni_v12_piper_rich import design as original


def design(task, base_seed=11230000):
    baseline = original(task)
    cases = read(task / "assets/cases_public_dev.json")["cases"]
    rows = []
    for j, v in enumerate(cases):
        number = int(v["product"].split("_")[1])
        n = 3 if number <= 22 else 6
        rng = np.random.default_rng(base_seed + 173 * j)
        for i in range(n):
            a, b = rng.uniform(-0.98, 0.98, 2)
            xy = np.asarray(v["item_xy_m"]) + np.array([0.035 * a, 0.065 * b])
            seed = base_seed + 100 * j + i
            rows.append(
                dict(
                    v,
                    case_id=f"carry_{seed}",
                    seed=seed,
                    regime="research",
                    item_xy_m=xy.tolist(),
                    item_yaw_deg=float(rng.uniform(-21, 21)),
                    partition="familiar" if number <= 22 else "unseen",
                    source_case=j,
                    object_number=number,
                )
            )
    all_rows = rows + baseline["rows"]
    assert len({r["seed"] for r in all_rows}) == len(all_rows)
    assert len({(r["product"], tuple(r["item_xy_m"])) for r in all_rows}) == len(all_rows)
    assert len(rows) == 234
    return dict(rows=rows, protocol={k: v for k, v in baseline.items() if k != "rows"})


def environment(task, cfg):
    import yaml
    from backend import PiperRetailPickBinBackend

    layouts = {r["seed"]: r for r in cfg["rows"]}

    class Research(PiperRetailPickBinBackend):
        def _resolve_case(self, regime, seed):
            assert regime == "research" and seed in layouts
            return dict(layouts[seed], split="dev")

    contract = yaml.safe_load((task / "task_contract.yaml").read_text())
    assert contract["evaluation"]["backend"] == "backend.py:PiperRetailPickBinBackend"
    return Research(task, contract), int(contract["evaluation"]["max_episode_steps"])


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
    tic = time.perf_counter()
    if kind == "teacher":
        from policies.qwen_pickbin import build_policy

        teacher = build_policy(env.task_info())
        teacher.reset(env.task_info())
        detail = None
    else:
        plan, detail = policy.choose(policy.forecast(x), kind)
        assert np.isfinite(plan).all() and plan.shape[1] == 14 and len(plan) < limit
        detail.update(plan=key(plan), length=len(plan))
    ms = 1000 * (time.perf_counter() - tic)
    if kind == "blend":
        np.testing.assert_array_equal(plan, policy.act(x, "blend"))
    for t in range(limit):
        action = teacher.act(obs) if kind == "teacher" else step(plan[t], t == len(plan) - 1)
        obs, done = env.step(action)
        if done:
            break
    if kind == "teacher":
        teacher.close()
    grade = env.grade()
    return dict(
        input=key(x),
        physics=state,
        max_diff=int(err.max()),
        diff2=int(np.count_nonzero(err > 1)),
        mismatches=int(np.count_nonzero(err)),
        choice=detail,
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
    cfg = design(a.task)
    policy = predictor.Fork(a.out)
    arms = ["blend", "raise", "paired", "shuffle", "select", "teacher"]
    dest = a.out / "fork"
    dest.mkdir(exist_ok=True)
    spec = dict(
        cfg=cfg,
        arms=arms,
        proof=policy.proof,
        source=digest(Path(__file__)),
        model=digest(Path(predictor.__file__)),
        train=digest(a.out / "layout.json"),
        primary="Paired versus blend, on novel placements of products excluded from fitting. Secondary safety and shuffled control. Select may also change the grasp. Development products reutilized at fresh poses.",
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
