"""Paired test of trained rhythmic action effects from RGB with matched integration and starting images."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import omni_v10_antmaze_local_gait_test as local
from . import omni_v12_ant_rhythm as rhythm
from . import omni_v12_ant_steering as steering
from .omni_v12_cache import file_digest, save_json


def evaluate(env, a, eye, bank, means, spread):
    rows = []
    for task in range(1, 6):
        spec = env.unwrapped.task_infos[task - 1]
        nxt = local.shortest_next_cells(
            env.unwrapped.maze_map, tuple(spec["init_ij"]), tuple(spec["goal_ij"])
        )
        for rep in range(20):
            seed = 7310000 + task * 100 + rep
            goal, center = local.render_adjacent_cell_goal_rgb(env, task, seed, nxt[0])
            obs, _, st = local.paired_reset(env, task, seed)

            import mujoco as mj

            model, state = env.unwrapped.model, env.unwrapped.data
            kind = mj.mjtState.mjSTATE_INTEGRATION
            exact = np.empty(mj.mj_stateSize(model, kind))
            mj.mj_getState(model, state, exact, kind)
            obs = obs.copy()

            def sha(x):
                return hashlib.sha256(x.tobytes()).hexdigest()

            g = eye(goal)
            data = {}
            for mode in ["heading", "open", "random"]:
                now, _, s = local.paired_reset(env, task, seed)
                render_error = np.abs(now.astype("int16") - obs)
                if not np.array_equal(st, s) or render_error.max() > 1 or render_error.mean() > 0.01:
                    raise ValueError("unpaired")
                mj.mj_setState(model, state, exact, kind)
                mj.mj_forward(model, state)
                mj.mj_setState(model, state, exact, kind)
                check = np.empty_like(exact)
                mj.mj_getState(model, state, check, kind)
                if not np.array_equal(check, exact):
                    raise ValueError("imprecise restore")
                now = obs.copy()
                rng = np.random.default_rng(seed + 777)
                series = []
                chosen = []
                next_at = 0
                actor = steering.Servo(eye, bank, means, spread, mode)
                for t in range(100):
                    if mode != "heading" and t >= next_at:
                        z = eye(now)
                        span = 48 if mode == "open" else 24
                        if mode == "feedback" and np.linalg.norm(z - g) < 8:
                            span = 8
                        j = (
                            rhythm.select(g - z, means, spread, span)
                            if mode != "random"
                            else int(rng.integers(len(bank)))
                        )
                        chosen.append(
                            dict(
                                t=t,
                                index=j,
                                predicted=means[j, span // 8 - 1].tolist(),
                                delta=(g - z).tolist(),
                            )
                        )
                        start = t
                        next_at = t + span if mode != "open" else 100
                    if mode == "heading":
                        u = actor.decide(now, g)
                        chosen = actor.choices
                    else:
                        u = bank[j, t - start]
                    now, _, term, trunc, info = env.step(u)
                    xy = np.asarray(info["xy"])
                    series.append(
                        dict(
                            distance=float(np.linalg.norm(xy - center)),
                            entered=bool(env.unwrapped.xy_to_ij(xy) in nxt),
                        )
                    )
                    if term or trunc:
                        break
                data[mode] = dict(
                    physics=sha(check),
                    render_error=float(render_error.mean()),
                    choices=chosen,
                    metrics=series,
                    crossed=any(x["entered"] for x in series),
                    center=min(x["distance"] for x in series) <= float(env.unwrapped._goal_tol),
                )
            rows.append(dict(task=task, seed=seed, images=sha(obs) + sha(goal), runs=data))
            save_json(a.out / "confirm.json", rows)
            if len(rows) % 4 == 0:
                print(
                    "confirm",
                    len(rows),
                    {k: [sum(x["runs"][k][m] for x in rows) for m in ("crossed", "center")] for k in data},
                    flush=True,
                )


def run(a):
    import ogbench

    a.out.mkdir(exist_ok=True, parents=True)
    spec = json.loads((a.base / "plan.json").read_text())
    assert spec["source"] == file_digest(Path(rhythm.__file__))
    bank = rhythm.actions(spec["seed"], spec["size"], 100)
    assert hashlib.sha256(bank.tobytes()).hexdigest() == spec["bank_hash"]
    eye = rhythm.Vision(spec["encoder"])
    files = sorted((a.base / "replay").glob("gait_*.json"))
    assert len(files) == spec["size"]
    rows = [json.loads(p.read_text()) for p in files]
    assert [row["gait"] for row in rows] == list(range(len(files)))
    means, spread = rhythm.fit(rows)
    settings = dict(
        primary="ever within center tolerance of the RGB target in 100 steps",
        secondary="ever enter an adjacent cell on a shortest path",
        controller=file_digest(Path(steering.__file__)),
        seeds=[7310000 + 100 * k + j for k in range(1, 6) for j in range(20)],
        source=file_digest(Path(__file__)),
        training=spec,
        data=[file_digest(p) for p in files],
    )
    lock = a.out / "plan.json"
    if lock.exists() and json.loads(lock.read_text()) != settings:
        raise ValueError("protocol changed")
    save_json(lock, settings)
    env = ogbench.make_env_and_datasets(local.ENV_NAME, env_only=True)
    try:
        evaluate(env, a, eye, bank, means, spread)
    finally:
        for name, x in tuple(vars(env.unwrapped).items()):
            if type(x).__name__ == "Renderer" and hasattr(x, "close"):
                x.close()
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    r = Path("results/multimodal/omni_v12/ant")
    p.add_argument("--out", type=Path, default=r / "confirmation_v1")
    p.add_argument("--base", type=Path, default=r / "rhythm_dev")
    run(p.parse_args())
