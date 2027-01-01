"""Goal-holding confirmation. Each controller starts from a copy of the
same post-disturbance MuJoCo data, and the same current and goal RGB arrays.
Score trajectories only after every branch. The selected goal is never
given to the environment. World coordinates are for auditing and scoring.
"""

import argparse
import copy
import hashlib
import time
from pathlib import Path

import cv2
import h5py  # noqa:F401
import numpy as np
import torch
from omegaconf import OmegaConf

from . import omni_v12_pfi_support as support
from . import omni_v12_pfi_sustain as sustain
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp
from .omni_v12_pfi_eval import hash_pair, noise
from .omni_v12_pfi_split import BASE, FILES, OUT, SEEDS, UP, register

ROOT = OUT.parent / "support_confirm"
ARMS = ["repaint", "balance", "adapt", "no_prediction"]


def spec():
    data, _ = register("cube")
    prev = [OUT.parent / f"{n}/cube/plan.json" for n in ["compound", "compound_new"]] + [
        sustain.ROOT / "plan.json"
    ]
    reserve = set(read(OUT.parent / "cube/index.json")["splits"]["reserve"])
    eligible = reserve - set(data["excluded"]) - {r["episode"] for f in prev for r in read(f)["rows"]}
    assert not set(data["train"]) & eligible
    rows = []
    with h5py.File(BASE / (FILES["cube"] + ".h5")) as f:
        steps = np.asarray(f["step_idx"]).reshape(-1)
        ep = np.asarray(f["ep_idx"]).reshape(-1)
        start = np.flatnonzero(steps == 0)
        assert np.array_equal(ep[start], np.arange(len(start)))
        for k in range(2):
            subset = sustain.schedule(eligible, np.bincount(ep), draw=48987293 + 3101 * k)
            eligible -= {r["episode"] for r in subset}
            for r in subset:
                r.update(reset=646070 + len(rows), noise=183311 + len(rows) // 50)
                rows.append(r)
    plan = dict(
        rows=rows,
        arms=ARMS,
        seeds=list(SEEDS),
        source=file_digest(Path(__file__)),
        deps={
            n: file_digest(Path(__file__).with_name("omni_v12_pfi_" + n + ".py"))
            for n in ["carry", "sustain", "support", "new_control", "new_panel", "eval"]
        },
        panels=file_digest(OUT / "cube/panels.json"),
        old=[file_digest(p) for p in prev],
        budget=110,
        noise=10,
        commit=25,
        primary="Within 20 mm at all of the final four commands. Compare adapt with repaint, then balance, then identical adaptation without predictive losses. Resample joint fits and 40 five-episode goal cycles.",
        secondary="10 and 40 mm held, first entry within 40 mm including disturbances, final errors, height above 50 mm.",
    )
    ROOT.mkdir(exist_ok=True)
    f = ROOT / "plan.json"
    if f.exists():
        assert read(f) == plan
    else:
        save_json(f, plan)
    return rows, start


def make(arm, fit):
    base = "disjoint" if arm == "no_prediction" else "repaint"
    a, w = sustain.actor(base, fit)
    if arm != "repaint":
        a = support.Support(a, "balance" if arm == "balance" else "adapt")
    return a, w


def run(fit, lo, hi):
    import mujoco as mj
    import stable_worldmodel as swm
    import stable_worldmodel.envs  # noqa: F401

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rows, start = spec()
    if not fit:
        return
    cfg = OmegaConf.load(UP / "pfi/configs/eval/cube.yaml")
    cfg.world.num_envs = 1
    cfg.world.max_episode_steps = 220
    cfg.world.terminate_at_goal = False
    cfg.world.visualize_info = False
    world = swm.World(**cfg.world, image_shape=(224, 224))
    env = world.envs.envs[0].unwrapped
    actors = {a: make(a, fit) for a in ARMS}
    dst = ROOT / f"s{fit}"
    dst.mkdir(exist_ok=True)
    lock = dst / "run.json"
    meta = dict(
        plan=file_digest(ROOT / "plan.json"),
        fit=fit,
        weights={a: w for a, (_, w) in actors.items()},
        mujoco=mj.__version__,
    )
    if lock.exists():
        assert read(lock) == meta
    else:
        save_json(lock, meta)

    def cur():
        return env._data.joint("object_joint_0").qpos[:3].copy()

    def snapshot():
        raw = np.empty(mj.mj_stateSize(env._model, mj.mjtState.mjSTATE_INTEGRATION))
        mj.mj_getState(env._model, env._data, raw, mj.mjtState.mjSTATE_INTEGRATION)
        return hashlib.sha256(raw.tobytes()).hexdigest()

    counts = np.zeros(len(ARMS), int)
    try:
        env.reset(seed=432)
        with h5py.File(BASE / (FILES["cube"] + ".h5")) as f:
            for j, r in enumerate(rows):
                if not lo <= j < hi:
                    continue
                out = dst / f"trial_{j:03}.json"
                if out.exists():
                    obj = read(out)
                    assert obj["run"] == file_digest(lock) and obj["index"] == j
                else:
                    i = start[r["episode"]] + r["t"]
                    g = start[r["target"]] + r["u"]
                    goal = f["pixels"][g]
                    np.random.seed(r["reset"])
                    mj.mj_resetData(env._model, env._data)
                    env.reset(seed=r["reset"])
                    env.set_state(qpos=f["qpos"][i], qvel=f["qvel"][i])
                    prefix = noise(r["noise"], 10, 5)[:, r["col"]]
                    traj = [cur()]
                    for a in prefix:
                        env.step(a.copy())
                        traj.append(cur())
                    image = env.render().copy()
                    assert image.shape == goal.shape == (224, 224, 3) and not env._reset_next_step
                    state = copy.copy(env._data)
                    sid = snapshot()
                    tracks = {}
                    for arm in np.random.default_rng(j + fit * 200).permutation(ARMS):
                        env._data = copy.copy(state)
                        assert snapshot() == sid and not env._reset_next_step
                        policy = actors[arm][0]
                        hashes = []
                        ms = []
                        xyz = []
                        commands = []
                        for step in range(4):
                            x = env.render().copy() if step else image.copy()
                            hashes.append(hash_pair(x, goal))
                            t = time.perf_counter()
                            if not step:
                                policy.reset(goal.copy())
                            move = policy.decide(x)
                            ms.append(1000 * (time.perf_counter() - t))
                            assert move.shape == (25, 5) and np.max(abs(move)) <= 1.00001
                            for a in move:
                                env.step(a.copy())
                                xyz.append(cur())
                                commands.append(a.copy())
                        tracks[str(arm)] = dict(
                            sid=sid,
                            hashes=hashes,
                            ms=ms,
                            xyz=np.stack(xyz).tolist(),
                            actions=np.stack(commands).tolist(),
                        )
                    target = f["qpos"][g][-7:-4]
                    assert np.allclose(target, f["privileged_block_0_pos"][g], atol=1e-6)
                    obj = dict(
                        index=j,
                        run=file_digest(lock),
                        target=target.tolist(),
                        prefix=prefix.tolist(),
                        before=np.stack(traj).tolist(),
                        tracks=tracks,
                    )
                    save_json(out, obj)
                counts += np.array(
                    [
                        np.linalg.norm(np.array(obj["tracks"][a]["xyz"][-4:]) - obj["target"], axis=1).max()
                        <= 0.02
                        for a in ARMS
                    ]
                )
                if j == lo or (j + 1) % 10 == 0:
                    print(stamp(), fit, j + 1, counts, flush=True)
    finally:
        world.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=int, choices=[0, *SEEDS], default=0)
    p.add_argument("--lo", type=int, default=0)
    p.add_argument("--hi", type=int, default=200)
    run(**vars(p.parse_args()))
