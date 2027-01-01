"""Audit native resets in separate processes. State is restricted to evaluation."""

import argparse
import hashlib

import numpy as np

from .omni_v12_ant_lane import ENV_NAME
from .omni_v12_ant_stride import ROOT_A
from .omni_v12_cache import save_json


def snapshot(env, task, seed):
    import mujoco as mj

    np.random.seed(seed)
    env.action_space.seed(seed)
    rgb, info = env.reset(seed=seed, options={"task_id": task})
    model, state = env.unwrapped.model, env.unwrapped.data
    kind = mj.mjtState.mjSTATE_INTEGRATION
    vec = np.empty(mj.mj_stateSize(model, kind))
    mj.mj_getState(model, state, vec, kind)
    return dict(
        rgb=rgb.copy(),
        goal=info["goal"].copy(),
        integration=vec,
        goal_xy=np.asarray(env.unwrapped.cur_goal_xy).copy(),
        pose=np.r_[state.qpos, state.qvel],
    )


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def run(a):
    import ogbench

    out = ROOT_A / "reset_check"
    out.mkdir(exist_ok=True, parents=True)
    env = ogbench.make_env_and_datasets(ENV_NAME, env_only=True)
    meta = []
    try:
        for start in (8610000, 9470000):
            for rep in range(2):
                for task in range(1, 6):
                    seed = start + 100 * task + rep
                    s = snapshot(env, task, seed)
                    np.savez_compressed(out / f"{a.index}_{seed}.npz", **s)
                    meta.append(dict(seed=seed, task=task, hashes={k: digest(x) for k, x in s.items()}))
    finally:
        for x in tuple(vars(env.unwrapped).values()):
            if type(x).__name__ == "Renderer" and hasattr(x, "close"):
                x.close()
        env.close()
    save_json(out / f"log_{a.index}.json", meta)


def audit():
    from .omni_v12_cycle import read

    out = ROOT_A / "reset_check"
    rows = []
    for entry in read(out / "log_0.json"):
        v = entry["seed"]
        copies = [np.load(out / f"{j}_{v}.npz") for j in range(3)]
        d = {k: np.ptp(np.stack([t[k] for t in copies]), axis=0) for k in copies[0].files}
        rows.append(
            dict(
                seed=v,
                metrics={
                    k: dict(max=float(x.max()), mean=float(x.mean()), different=int(np.count_nonzero(x)))
                    for k, x in d.items()
                },
            )
        )
        for f in copies:
            f.close()
    result = {
        k: {n: max(r["metrics"][k][n] for r in rows) for n in ("max", "mean", "different")}
        for k in rows[0]["metrics"]
    }
    save_json(out / "audit.json", dict(summary=result, rows=rows))
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int)
    a = p.parse_args()
    run(a) if a.index is not None else audit()
