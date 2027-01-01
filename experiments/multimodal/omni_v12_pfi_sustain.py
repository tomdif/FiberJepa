"""Independent, nonterminating test of goal precision after a disturbance.
Reset MuJoCo's full integration state before each trial. Use the archived goal
image only. Keep the target out of the physical simulation, including scoring.
Only the reporting code may read the target position from the file.
"""

import argparse
import time
from pathlib import Path

import cv2
import h5py  # noqa: F401
import numpy as np
import torch
from omegaconf import OmegaConf

from . import omni_v12_pfi_new_control as control
from . import omni_v12_pfi_new_panel as pairs
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp
from .omni_v12_pfi_eval import hash_pair, noise
from .omni_v12_pfi_split import BASE, FILES, OUT, SEEDS, UP, register

ROOT = OUT.parent / "sustain"
ARMS = ["carry", "repaint", "disjoint"]


def schedule(eligible, lengths, draw=514749):
    rng = np.random.default_rng(draw)
    ids = rng.choice(sorted(eligible), size=100, replace=False)
    t = rng.integers(0, lengths[ids] - 25)
    rows = []
    for i in range(20):
        idx = rng.permutation(5) + 5 * i
        lookup = dict(zip(idx, np.roll(idx, 1), strict=True))
        for j in range(i * 5, i * 5 + 5):
            k = lookup[j]
            rows.append(
                dict(
                    episode=int(ids[j]),
                    t=int(t[j]),
                    target=int(ids[k]),
                    u=int(t[k]) + 25,
                    reset=240467 + j,
                    noise=412387 + j // 50,
                    col=j % 50,
                )
            )
    return rows


def spec():
    data, _ = register("cube")
    index = read(OUT.parent / "cube/index.json")
    old = [OUT.parent / f"{k}/cube/plan.json" for k in ["compound", "compound_new"]]
    allowed = (
        set(index["splits"]["reserve"])
        - set(data["excluded"])
        - {r["episode"] for f in old for r in read(f)["rows"]}
    )
    assert not allowed.intersection(data["train"])
    with h5py.File(BASE / (FILES["cube"] + ".h5")) as d:
        ep = np.asarray(d["ep_idx"]).reshape(-1)
        offsets = np.flatnonzero(np.asarray(d["step_idx"]).reshape(-1) == 0)
        lengths = np.bincount(ep)
        assert np.array_equal(ep[offsets], np.arange(len(lengths)))
    plan = dict(
        source=file_digest(Path(__file__)),
        panels=file_digest(OUT / "cube/panels.json"),
        old=[file_digest(k) for k in old],
        rows=schedule(allowed, lengths),
        budget=110,
        noise=10,
        commit=25,
        arms=ARMS,
        seeds=list(SEEDS),
        primary="Last 4 commands all within 20 mm of the archived goal. Compare repaint to carry and to disjoint. Same 100 tasks in 20 groups of five. No early termination.",
        secondary="Last four within 10 and 40 mm. Final Euclidean error, entry within 40 mm at any command, and targets >50 mm above world origin.",
    )
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "plan.json"
    if path.exists():
        assert read(path) == plan
    else:
        save_json(path, plan)
    return plan, offsets


def actor(arm, fit):
    return (control if arm == "disjoint" else pairs).make("cube", arm, fit)


def run(arm, fit):
    import mujoco as mj
    import stable_worldmodel as swm
    import stable_worldmodel.envs  # noqa: F401

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    plan, start = spec()
    if arm == "lock":
        return
    cfg = OmegaConf.load(UP / "pfi/configs/eval/cube.yaml")
    cfg.world.num_envs = 1
    cfg.world.max_episode_steps = 220
    cfg.world.terminate_at_goal = False
    cfg.world.visualize_info = False
    world = swm.World(**cfg.world, image_shape=(224, 224))
    env = world.envs.envs[0].unwrapped
    agent, w = actor(arm, fit)
    dest = ROOT / f"{arm}_{fit}"
    dest.mkdir(exist_ok=True)
    lock = dest / "run.json"
    meta = dict(weights=w, fit=fit, method=arm, plan=file_digest(ROOT / "plan.json"), mujoco=mj.__version__)
    if lock.exists():
        assert read(lock) == meta
    else:
        save_json(lock, meta)
    ok = []

    def current():
        return env._data.joint("object_joint_0").qpos[:3].copy()

    try:
        env.reset(seed=123)
        with h5py.File(BASE / (FILES["cube"] + ".h5")) as f:
            for j, r in enumerate(plan["rows"]):
                out = dest / f"trial_{j:03}.json"
                if out.exists():
                    item = read(out)
                    assert item["run"] == file_digest(lock) and item["index"] == j
                else:
                    s = start[r["episode"]] + r["t"]
                    g = start[r["target"]] + r["u"]
                    goal = f["pixels"][g]
                    assert goal.shape == (224, 224, 3)
                    mj.mj_resetData(env._model, env._data)
                    np.random.seed(r["reset"])
                    env.reset(seed=r["reset"])
                    env.set_state(qpos=f["qpos"][s], qvel=f["qvel"][s])
                    xyz = [current()]
                    cmd = noise(r["noise"], 10, 5)[:, r["col"]]
                    actions = []
                    for a in cmd:
                        env.step(a.copy())
                        actions.append(a.copy())
                        xyz.append(current())
                    initial = np.r_[env._data.qpos.copy(), env._data.qvel.copy()]
                    hashes = []
                    ms = []
                    for b in range(4):
                        image = env.render()
                        assert image.shape == goal.shape
                        hashes.append(hash_pair(image, goal))
                        t = time.perf_counter()
                        if not b:
                            agent.reset(goal)
                        move = agent.decide(image)
                        ms.append(1e3 * (time.perf_counter() - t))
                        assert move.shape == (25, 5) and np.max(abs(move)) <= 1.00001
                        for a in move:
                            env.step(a.copy())
                            actions.append(a.copy())
                            xyz.append(current())
                    # Ground truth is first read after all actions have been executed.
                    target = f["qpos"][g][-7:-4]
                    assert np.allclose(target, f["privileged_block_0_pos"][g], atol=1e-6)
                    item = dict(
                        index=j,
                        run=file_digest(lock),
                        state=initial.tolist(),
                        hashes=hashes,
                        ms=ms,
                        actions=np.stack(actions).tolist(),
                        xyz=np.stack(xyz).tolist(),
                        target=target.tolist(),
                    )
                    save_json(out, item)
                d = np.linalg.norm(np.array(item["xyz"]) - item["target"], axis=1)
                ok.append(
                    [d[1:].min() <= 0.04, *[max(d[-4:]) <= m for m in [0.04, 0.02, 0.01]], d[-1] * 1000]
                )
                if j == 0 or (j + 1) % 10 == 0:
                    print(
                        stamp(),
                        arm,
                        fit,
                        j + 1,
                        np.sum(ok, 0)[:4],
                        np.median(np.array(ok)[:, -1]),
                        flush=True,
                    )
    finally:
        world.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=ARMS + ["lock"], required=True)
    p.add_argument("--fit", type=int, choices=SEEDS, default=3072)
    run(**vars(p.parse_args()))
