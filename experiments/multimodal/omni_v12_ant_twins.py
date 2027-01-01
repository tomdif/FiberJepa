"""Do held-out AntMaze decisions follow the image or a memorized route?
The evaluator picks targets in opposite branches and scores a target swap.
All fits and swaps receive locked frames. Only evaluation touches physics.
"""

import argparse
import hashlib
from collections import deque
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_ant_lane as lane
from .omni_v12_ant_lane import ENV_NAME, Route, Vision, Walker
from .omni_v12_ant_stride import Stride
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp
from .omni_v12_ogbench_cache import CACHE, OUT

DST = OUT / "twins"


def tasks(env):
    u = env.unwrapped
    cells = {tuple(x.tolist()) for x in np.argwhere(np.asarray(u.maze_map) == 0)}
    banned = {(tuple(t["init_ij"]), tuple(t["goal_ij"])) for t in u.task_infos}
    pairs = []

    def distances(origin):
        pool = deque([origin])
        d = {origin: 0}
        while pool:
            x, y = pool.popleft()
            for v in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]:
                if v in cells and v not in d:
                    d[v] = 1 + d[x, y]
                    pool.append(v)
        return d

    dist = {i: distances(i) for i in cells}
    for x in sorted(cells):
        goals = [y for y in sorted(cells) if (x, y) not in banned and 4 <= dist[x][y] <= 10]
        for y in goals:
            for z in goals:
                if y < z and dist[y][z] == dist[x][y] + dist[x][z]:
                    pairs.append([x, y, z])
    rng = np.random.default_rng(728169)
    order = rng.permutation(len(pairs))[:20]
    if len(order) < 20:
        raise RuntimeError(len(pairs))
    return [pairs[j] for j in order]


def reset(env, seed, x, y):
    import mujoco as mj

    np.random.seed(seed)
    env.action_space.seed(seed)
    im, info = env.reset(seed=seed, options={"task_info": {"init_ij": tuple(x), "goal_ij": tuple(y)}})
    model, data = env.unwrapped.model, env.unwrapped.data
    kind = mj.mjtState.mjSTATE_INTEGRATION
    q = np.empty(mj.mj_stateSize(model, kind))
    mj.mj_getState(model, data, q, kind)
    return dict(
        start=im.copy(),
        goal=info["goal"].copy(),
        state=q,
        pose=np.r_[data.qpos, data.qvel],
        destination=np.asarray(env.unwrapped.cur_goal_xy).copy(),
    )


def plan(env):
    DST.mkdir(exist_ok=True, parents=True)
    if (DST / "plan.json").exists():
        return
    trials = []
    for j, (x, y, z) in enumerate(tasks(env)):
        seed = 4911000 + j
        frames = [reset(env, seed, x, g) for g in [y, z]]
        assert np.array_equal(frames[0]["pose"], frames[1]["pose"])
        assert np.abs(frames[0]["start"].astype(int) - frames[1]["start"]).max() <= 1
        file = DST / f"pair_{j}.npz"
        values = {f"{key}{i}": v for i, r in enumerate(frames) for key, v in r.items()}
        np.savez_compressed(file, **values)
        trials.append(dict(seed=seed, x=x, y=y, z=z, sha=file_digest(file)))
    save_json(
        DST / "plan.json",
        dict(
            when=stamp(),
            source=file_digest(Path(__file__)),
            policy=file_digest(Path(lane.__file__)),
            weights=read(OUT / "weights.json")["fits"],
            pairs=trials,
            criterion="40 unseen goals on 20 paired starts, native success in 1000 commands, correct goal vs opposite branch. Same initial pixels per pair, saved goal pixels and integration.",
        ),
    )


def run(env, fit):
    import mujoco as mj

    lock = read(DST / "plan.json")
    assert lock["source"] == file_digest(Path(__file__)) and lock["policy"] == file_digest(
        Path(lane.__file__)
    )
    name = f"full_{fit}"
    weights = OUT / name / "model_8500.pt"
    assert file_digest(weights) == lock["weights"][name]
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    policy = Stride()
    policy.load_state_dict(ck["state"])
    with np.load(CACHE / "video.npz") as db:
        graph = Route(db["z"])
    actor = Walker(policy, Vision(ck["spec"]["spec"]), graph, 14.0, 1.18)
    rows = []
    for j, trial in enumerate(lock["pairs"]):
        f = DST / f"pair_{j}.npz"
        assert file_digest(f) == trial["sha"]
        with np.load(f) as db:
            for k, key in enumerate(["y", "z"]):
                for wrong in (0, 1):
                    snap = reset(env, trial["seed"], trial["x"], trial[key])
                    assert np.array_equal(snap["state"], db[f"state{k}"])
                    assert np.array_equal(snap["destination"], db[f"destination{k}"])
                    assert np.abs(snap["start"].astype(int) - db["start0"]).max() <= 1
                    model, data = env.unwrapped.model, env.unwrapped.data
                    mj.mj_setState(model, data, db[f"state{k}"], mj.mjtState.mjSTATE_INTEGRATION)
                    obs = db["start0"]
                    target = db[f"goal{k ^ wrong}"]
                    actor.reset(target)
                    for t in range(1000):
                        if t % 5 == 0:
                            u = actor.decide(obs)
                        obs, _, term, trunc, info = env.step(u[t % 5])
                        if term or trunc or info["success"]:
                            break
                    rows.append(
                        dict(
                            pair=j,
                            side=k,
                            swapped=wrong,
                            inputs=hashlib.sha256(db["start0"].tobytes() + target.tobytes()).hexdigest(),
                            success=int(info["success"]),
                            steps=t + 1,
                        )
                    )
        save_json(DST / f"fit_{fit}.json", dict(fit=fit, plan=file_digest(DST / "plan.json"), rows=rows))
        print(
            fit, len(rows), [sum(r["success"] for r in rows if r["swapped"] == v) for v in (0, 1)], flush=True
        )


if __name__ == "__main__":
    import ogbench

    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=int, default=0)
    a = p.parse_args()
    env = ogbench.make_env_and_datasets(ENV_NAME, env_only=True)
    try:
        if a.fit:
            run(env, a.fit)
        else:
            plan(env)
    finally:
        for x in tuple(vars(env.unwrapped).values()):
            if type(x).__name__ == "Renderer" and hasattr(x, "close"):
                x.close()
        env.close()
