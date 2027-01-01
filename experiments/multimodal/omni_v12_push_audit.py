"""Post-hoc diagnostic replay of saved PushT actions. Development only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .omni_v12_cache import save_json
from .omni_v12_evaluate import restore_start


def classify(dist, angle, moved, hold, threshold, theta):
    pos = dist < threshold
    ori = angle < theta
    if np.any(pos & ori):
        return "lost_hold"
    if moved.max() < 1:
        return "no_motion"
    if pos.any():
        return "missed_orientation"
    if dist.min() < threshold * 1.5 and ori[dist.argmin()]:
        return "near_position"
    if not ori.any():
        return "missed_both"
    return "missed_position"


def main():
    from fiber.data import Archive
    from fiber.evaluate import close_env, make_env

    from .omni_v10_clear_lewm_strict import _configure_pair, _import_clear_lewm

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", nargs="+", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("results/multimodal/omni_v12/pusht"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--clear", type=Path, default=Path("scratch/CLEAR-LeWM"))
    a = p.parse_args()
    _, manifests, protocols, runner = _import_clear_lewm(a.clear)
    src = manifests.load_manifest(a.clear / "manifests/v0.9/pusht/strict-seed0-n100.json")
    spec = protocols.protocol_from_dict(src["protocol"], strict=True)
    db = Archive("pusht", root=a.data)
    env = make_env("pusht")
    try:
        shim = SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)]))
        runner._install_task_success(shim, "pusht", spec)
        for folder in a.reports:
            info = json.loads((folder / "summary.json").read_text())
            if not info["complete"] or any(
                info["meta"][k] != v
                for k, v in dict(task="pusht", mode="strict", seed=0, split="dev", budget=50).items()
            ):
                raise RuntimeError("Dev only")
            groups = {}
            rows = []
            for file in sorted(folder.glob("task_*.json")):
                row = json.loads(file.read_text())
                if row["key"] != info["key"]:
                    raise ValueError("Mixed records")
                view, _, key = restore_start(
                    db, env, row["pair"], row["seed"], a.root / "resets/dev_strict_0", _configure_pair
                )
                if key != row["reset_hash"]:
                    raise RuntimeError("Different reset")
                initial = np.asarray(env._get_obs()).copy()
                target = np.asarray(env.goal_state)
                states = []
                for step, u in enumerate(row["actions"], start=1):
                    values, _, done, _, _ = view.step(np.asarray(u, dtype="float64"))
                    s = np.asarray(values["state"])
                    dist = float(np.linalg.norm(s[2:4] - target[2:4]))
                    turn = float(abs(np.degrees((s[4] - target[4] + np.pi) % (2 * np.pi) - np.pi)))
                    shift = float(np.linalg.norm(s[2:4] - initial[2:4]))
                    if done != (row["hit"] == step):
                        raise ValueError("Replay diverged")
                    states.append((dist, turn, shift, int(env._clear_lewm_hold_count)))
                dist, turn, moved, hold = np.asarray(states).T
                why = (
                    "solved"
                    if row["solved"]
                    else classify(
                        dist, turn, moved, hold, spec.pusht_position_threshold, spec.pusht_angle_threshold_deg
                    )
                )
                groups[why] = groups.get(why, 0) + 1
                combined = np.maximum(
                    dist / spec.pusht_position_threshold, turn / spec.pusht_angle_threshold_deg
                )
                rows.append(
                    dict(
                        task=file.stem,
                        hit=row["hit"],
                        reason=why,
                        best=float(combined.min()),
                        best_step=int(combined.argmin() + 1),
                        last=float(combined[-1]),
                        best_hold=int(hold.max()),
                        first_motion=int(np.argmax(moved > 1) + 1) if moved.max() > 1 else None,
                        trajectory=states,
                    )
                )
            save_json(
                folder / "audit.json",
                dict(counts={k: v for k, v in groups.items() if k != "solved"}, replay=rows),
            )
            print(
                folder, groups, "within 1.5x", sum(r["best"] < 1.5 and not r["hit"] for r in rows), flush=True
            )
    finally:
        close_env(env)
        db.close()


if __name__ == "__main__":
    main()
