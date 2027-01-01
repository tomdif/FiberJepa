"""Record RGB and teacher commands from an existing public PiPER simulation.

This is a development data generator for the official public MuJoCo example.
It never connects to a robot. The built-in RGB-D teacher has access to public
joint readings, whereas the output excludes depth, joint readings, labels,
and teacher metadata. This does not recreate the authors' Isaac demonstrations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def frame(rgb):
    # 480x640 to 120x160, per-channel area pooling.
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError(rgb.shape)
    return np.round(rgb.reshape(120, 4, 160, 4, 3).mean((1, 3))).astype(np.uint8)


def commands(action):
    # Record missing targets explicitly. Never fill in unobserved values with
    # privileged state or quietly assume that zero is a safe hold.
    values = []
    for arm in ("left", "right"):
        q = action.joint_targets.get(arm)
        values.extend([np.nan] * 6 if q is None else np.asarray(q).reshape(6))
        values.append((action.gripper_targets or {}).get(arm, np.nan))
    return np.asarray(values, np.float64)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(a):
    # Use the released example's task adapter and classical teacher only.
    import yaml
    from backend import PiperRetailPickBinBackend
    from policies.qwen_pickbin import build_policy

    if a.out.resolve().is_relative_to(a.task.resolve()):
        raise ValueError("Use a separate output directory")
    if not (a.task / "runs/binding.json").exists():
        raise ValueError("Expected validated development task")
    a.out.mkdir(parents=True, exist_ok=True)
    cfg_file = a.task / "task_contract.yaml"
    contract = yaml.safe_load(cfg_file.read_text())
    if contract["evaluation"]["backend"] != "backend.py:PiperRetailPickBinBackend":
        raise ValueError("Unexpected simulator")
    roles = ("front", "left_wrist", "right_wrist")
    env = PiperRetailPickBinBackend(a.task, contract)
    try:
        for regime, seeds in env.list_regimes("dev").items():
            for seed in seeds:
                name = f"{regime}_{seed:04d}"
                dst = a.out / (name + ".npz")
                record = a.out / (name + ".json")
                if record.exists():
                    saved = json.loads(record.read_text())
                    if (
                        digest(dst) != saved["sha"]
                        or saved["stride"] != a.stride
                        or saved["recorder"] != digest(Path(__file__))
                    ):
                        raise ValueError("Prior collection mismatch")
                    continue
                obs = env.reset(regime, seed)
                policy = build_policy(env.task_info())
                policy.reset(env.task_info())
                rgb = []
                cmd = []
                flags = []
                indices = []
                try:
                    for i in range(int(contract["evaluation"]["max_episode_steps"])):
                        if i % a.stride == 0:
                            rgb.append(np.stack([frame(obs.cameras[cam].rgb) for cam in roles]))
                            indices.append(i)
                        action = policy.act(obs)
                        cmd.append(commands(action))
                        flags.append((action.hold, action.done))
                        obs, done = env.step(action)
                        if done:
                            break
                    rgb.append(np.stack([frame(obs.cameras[cam].rgb) for cam in roles]))
                    indices.append(len(cmd))
                    grade = env.grade()
                finally:
                    policy.close()
                temp = dst.with_suffix(".partial")
                with temp.open("wb") as f:
                    np.savez_compressed(
                        f, rgb=np.stack(rgb), frame_index=indices, actions=np.stack(cmd), hold_done=flags
                    )
                os.replace(temp, dst)
                info = dict(
                    source="InSpatio public MuJoCo development example",
                    views=roles,
                    stride=a.stride,
                    steps=len(cmd),
                    frames=len(rgb),
                    success=bool(grade.success),
                    safe=bool(grade.safety_passed),
                    missing_values=int(np.isnan(cmd).sum()),
                    held_steps=sum(int(x[0]) for x in flags),
                    sha=digest(dst),
                    backend=digest(a.task / "backend.py"),
                    contract=digest(cfg_file),
                    teacher=digest(a.task / "policies/qwen_pickbin.py"),
                    recorder=digest(Path(__file__)),
                )
                record.write_text(json.dumps(info, indent=2))
                print(name, info, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stride", type=int, default=10)
    args = p.parse_args()
    if args.stride < 1:
        p.error("stride must be positive")
    run(args)
