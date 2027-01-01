"""Audit repeated image acquisition separately from control outcomes.

The verifier hashes the physics state only to distinguish renderer noise
from simulator variation. No policy, fit or action decision uses these data.
"""

import argparse
import hashlib
import os
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import ogbench  # noqa: F401

from . import omni_v12_margin_eval as replay
from .omni_v12_cache import file_digest, save_json

OUT = replay.OUT.parent / "pixel_check"
read = replay.f.read
CASES = [2, 7, 15, 25, 28, 30]
N = 4


def state(env):
    d = env.unwrapped.data
    return hashlib.sha256(
        b"".join(
            getattr(d, k).tobytes()
            for k in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart", "mocap_pos", "mocap_quat")
        )
    ).hexdigest()


def test(e, i, j):
    keys = replay.starts(i, j)
    d = e.action_space.shape[0]
    u = replay.policy.paths(keys[1])[0, :, :, :d]
    out = []
    first = None
    for rep in range(N):
        tic = time.monotonic()
        seq, _ = replay.begin(e, i, keys, [], {}, dict(mean=0.0, peak=0, shared=0))
        xs = [state(e)]
        for block in u:
            for a in block:
                x, _, end, cut, _ = e.step(a.copy())
                assert not (end or cut)
                xs.append(state(e))
            seq.append(x)
        images = np.stack(seq)
        repeat = np.stack([e.unwrapped.compute_observation() for k in range(5)])
        if first is None:
            first = images
        delta = abs(images.astype(np.int16) - first)
        fixed = abs(repeat.astype(np.int16) - repeat[:1])
        out.append(
            dict(
                states=xs,
                rgb=replay.f.sha(images),
                mean=float(delta.mean()),
                worst=int(delta.max()),
                static_mean=float(fixed.mean()),
                static_max=int(fixed.max()),
                seconds=time.monotonic() - tic,
            )
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["gpu", "cpu"], required=True)
    args = parser.parse_args()
    destination = OUT / args.device
    destination.mkdir(parents=True, exist_ok=True)
    plan = destination / "plan.json"
    # Recheck the six excluded Scene cases and two controls on other sensors.
    probes = {2: CASES, 1: [3, 11], 3: [3, 11]}
    spec = dict(
        device=args.device,
        cases={str(k): v for k, v in probes.items()},
        reps=N,
        parent=file_digest(replay.OUT / "plan.json"),
        code=file_digest(Path(__file__)),
        api=file_digest(Path(replay.__file__)),
        threads=os.environ.get("LP_NUM_THREADS"),
        criterion="Only a replay check of the rendering system. Same inputs and random seeds. Four resets each. Hash physics after every command. Re-render the last unmoving state five times. Compare exact matches, maximum deviation, mean deviation and timing. Do not replace or rescue excluded outcomes.",
    )
    if plan.exists():
        assert read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    for j, indices in probes.items():
        name = replay.TASKS[j]
        e = gym.make(name)
        try:
            e.reset(seed=3141777, options={"task_id": 1})
            from OpenGL import GL

            GL.glGetError()
            renderer = GL.glGetString(GL.GL_RENDERER).decode()
            assert ("llvmpipe" in renderer) == (args.device == "cpu")
            for i in indices:
                path = destination / f"group_{j}_case_{i:03}.json"
                if path.exists():
                    assert read(path)["plan"] == lock
                    continue
                data = test(e, i, j)
                save_json(path, dict(plan=lock, task=name, i=i, renderer=renderer, rows=data))
                print(j, i, round(sum(r["seconds"] for r in data), 2), flush=True)
        finally:
            e.close()
            for k, obj in tuple(vars(e.unwrapped).items()):
                if k.endswith("renderer") and hasattr(obj, "close"):
                    obj.close()


if __name__ == "__main__":
    main()
