"""One immutable integration state, goal and initial RGB pair per fixed Cube start."""

from __future__ import annotations

import fcntl
import hashlib
import os

import numpy as np


def hash_arrays(*values):
    h = hashlib.sha256()
    for x in values:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def restore(env, folder, seed, start, goal):
    import mujoco as mj

    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"state_{seed}.npz"
    m, d = env.u.model, env.u.data
    spec = mj.mjtState.mjSTATE_INTEGRATION
    integration = np.empty(mj.mj_stateSize(m, spec), np.float64)
    mj.mj_getState(m, d, integration, spec)
    pose = np.r_[d.qpos, d.qvel, d.mocap_pos.ravel(), d.mocap_quat.ravel(), env._goal_ref]
    shape = hash_arrays(m.body_mass, m.body_inertia, m.geom_friction, m.cam_pos, m.cam_quat, m.geom_size)
    with (folder / ".lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if not file.exists():
            tmp = file.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f, start=start, goal=goal, integration=integration, pose=pose, shape=shape
                )
            os.replace(tmp, file)
        with np.load(file, allow_pickle=False) as cache:
            if str(cache["shape"]) != shape or not np.array_equal(cache["pose"], pose):
                raise ValueError(f"Model, pose or goal changed at {seed}")
            start0, goal0, saved = cache["start"], cache["goal"], cache["integration"]
    mj.mj_setState(m, d, saved, spec)
    mj.mj_forward(m, d)
    mj.mj_setState(m, d, saved, spec)
    checked = np.empty_like(saved)
    mj.mj_getState(m, d, checked, spec)
    if not np.array_equal(checked, saved):
        raise RuntimeError("Integration restoration failed")

    def discrepancy(x, y):
        delta = np.abs(x.astype("int32") - y.astype("int32"))
        return dict(mean=float(delta.mean()), max=int(delta.max()), fraction=float((delta > 0).mean()))

    diagnostics = dict(
        raw_start=discrepancy(start, start0),
        raw_goal=discrepancy(goal, goal0),
        physics_before=hash_arrays(integration),
        physics_after=hash_arrays(checked),
        geometry=shape,
    )
    return start0, goal0, hash_arrays(checked, pose, start0, goal0), diagnostics
