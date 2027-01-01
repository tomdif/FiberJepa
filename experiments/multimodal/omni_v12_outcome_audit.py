"""Replay saved actions to audit Cube failures. No diagnostics are supplied to a policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .omni_v12_cache import save_json
from .omni_v12_evaluate import restore_start


def main():
    from fiber.data import Archive
    from fiber.evaluate import close_env, make_env

    from .omni_v10_clear_lewm_strict import _configure_pair, _import_clear_lewm

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, nargs="+", required=True)
    p.add_argument("--root", type=Path, default=Path("results/multimodal/omni_v12/cube"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--clear", type=Path, default=Path("scratch/CLEAR-LeWM"))
    a = p.parse_args()
    _, manifests, protocols, runner = _import_clear_lewm(a.clear)
    panel = manifests.load_manifest(a.clear / "manifests" / "v0.9" / "cube" / "strict-seed0-n100.json")
    spec = protocols.protocol_from_dict(panel["protocol"], strict=True)
    db = Archive("cube", root=a.data)
    env = make_env("cube")
    try:
        shim = SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)]))
        runner._install_task_success(shim, "cube", spec)
        for folder in a.reports:
            info = json.loads((folder / "summary.json").read_text())
            if any(
                info["meta"][k] != v for k, v in dict(task="cube", mode="strict", seed=0, split="dev").items()
            ):
                raise ValueError("Dev-only diagnostic")
            group = {}
            errors = []
            for fname in sorted(folder.glob("task_*.json")):
                row = json.loads(fname.read_text())
                if row["key"] != info["key"]:
                    raise RuntimeError("Unexpected trial")
                if row["solved"]:
                    continue
                view, _, identity = restore_start(
                    db, env, row["pair"], row["seed"], a.root / "resets/dev_strict_0", _configure_pair
                )
                if identity != row["reset_hash"]:
                    raise RuntimeError("Different initial conditions")
                idx = env._cube_target_mocap_ids[0]
                xyz = env.data.mocap_pos[idx].copy()
                quat = env.data.mocap_quat[idx].copy()
                states = []
                for u in row["actions"]:
                    _, _, done, _, _ = view.step(np.asarray(u, dtype="float64"))
                    pose = env.data.joint("object_joint_0").qpos.copy()
                    angle = float(runner.cube_symmetry_angle_deg(pose[None, 3:], quat[None])[0])
                    distance = float(np.linalg.norm(pose[:3] - xyz))
                    states.append((distance, angle, env._clear_lewm_hold_count))
                    if done:
                        raise RuntimeError("Unreproducible miss")
                arr = np.asarray(states)
                delta = abs(min(arr[:, 0].min(), row["initial_m"]) - row["best_m"])
                if delta > 1e-6:
                    raise RuntimeError(f"Replay diverged by {delta}")
                close = arr[:, 0] <= spec.cube_position_threshold_m
                both = close & (arr[:, 1] <= spec.cube_orientation_threshold_deg)
                reason = (
                    "missed_position"
                    if not close.any()
                    else "missed_orientation"
                    if not both.any()
                    else "lost_hold"
                )
                group[reason] = group.get(reason, 0) + 1
                errors.append(
                    dict(
                        task=fname.stem,
                        reason=reason,
                        frames_in_position=int(close.sum()),
                        best_angle_in_position=float(arr[close, 1].min()) if close.any() else None,
                        best_hold=int(arr[:, 2].max()),
                        first_position=int(np.argmax(close) + 1) if close.any() else None,
                        min_m=float(arr[:, 0].min()),
                        trajectory=states,
                    )
                )
            save_json(folder / "audit.json", dict(summary=info["summary"], counts=group, misses=errors))
            print(folder, group, "reproduced", len(errors), flush=True)
    finally:
        close_env(env)
        db.close()


if __name__ == "__main__":
    main()
