"""Paired 25-command CLEAR tests. The original v10 and v11 planners are used verbatim.
Only the evaluator reads simulator state. Each completed pair can be resumed independently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

BUDGET = 25
SEEDS = (0, 1, 42)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def compare(rows, reps=10000):
    """Draw whole episodes together across all three evaluation manifests."""
    if not rows:
        return {"n": 0}
    _, idx = np.unique([r["episode_id"] for r in rows], return_inverse=True)
    wins = np.array([[int(r[k]["solved"]) for k in ("v10", "v11")] for r in rows])
    diff = wins[:, 1] - wins[:, 0]
    sizes = np.bincount(idx)
    margin = np.bincount(idx, weights=diff)
    boot = None
    if len(sizes) > 1:
        sample = np.random.default_rng(20261218).integers(len(sizes), size=(reps, len(sizes)))
        effects = margin[sample].sum(1) / sizes[sample].sum(1)
        boot = np.round(np.quantile(100 * effects, [0.025, 0.975]), 2).tolist()
    return {
        "n": len(rows),
        "distinct_episodes": len(sizes),
        "v10_wins": int(wins[:, 0].sum()),
        "v11_wins": int(wins[:, 1].sum()),
        "gain_pp": round(100 * float(diff.mean()), 2),
        "ci95_episode_pp": boot,
        "gained": int((diff > 0).sum()),
        "lost": int((diff < 0).sum()),
        "both": int((wins.sum(1) == 2).sum()),
        "neither": int((wins.sum(1) == 0).sum()),
    }


class PairedCubeView:
    """Give both policies identical first pixels. Subsequent observations are live."""

    def __init__(self, env, first):
        self.env = env
        self.first = first

    def render(self):
        return self.first.copy() if self.first is not None else self.env.render()

    def step(self, action):
        self.first = None
        return self.env.step(action)


def cube_start(env, snapshot):
    """Restore all integration inputs, including randomized control and solver warm starts."""
    import mujoco as mj

    spec = mj.mjtState.mjSTATE_INTEGRATION
    model, data = env.model, env.data

    def read():
        flat = np.empty(mj.mj_stateSize(model, spec), dtype=np.float64)
        mj.mj_getState(model, data, flat, spec)
        return flat

    pose = np.concatenate([data.qpos, data.qvel, data.mocap_pos.ravel(), data.mocap_quat.ravel()])
    if snapshot is None:
        snapshot = (pose, read(), None)
    elif not np.array_equal(pose, snapshot[0]):
        raise RuntimeError("Mismatched archived Cube state or target")
    mj.mj_setState(model, data, snapshot[1], spec)
    mj.mj_forward(model, data)
    # Preserve the initialized solver seed even if mj_forward refreshed it.
    mj.mj_setState(model, data, snapshot[1], spec)
    if snapshot[2] is None:
        snapshot = (pose, snapshot[1], env.render().copy())
    return snapshot, read(), PairedCubeView(env, snapshot[2])


def matched_pair(db, env, pair, seed, configure, planners, reverse):
    """Use independent resets, the same planner RNG, and the original success wrapper."""
    row = {}
    axes = int(db.act.shape[1])
    snapshot = None
    for label in ("v11", "v10") if reverse else ("v10", "v11"):
        np.random.seed(seed)
        torch.manual_seed(seed)
        random.seed(seed)
        if db.task == "cube":
            env.np_random = np.random.default_rng(seed)
        goal = configure(db, env, int(pair["start_row"]), int(pair["goal_row"]), seed)
        if db.task == "cube":
            snapshot, state, view = cube_start(env, snapshot)
        else:
            state = np.asarray(env._get_obs())
            view = env
        hashes = {
            "start_rgb": digest(view.render().tobytes()),
            "goal_rgb": digest(goal.tobytes()),
            "state": digest(state.tobytes()),
        }
        if row.setdefault("hashes", hashes) != hashes:
            raise RuntimeError(f"Reset mismatch in {db.task} for {seed}: {row['hashes']} vs {hashes}")
        if getattr(env, "_clear_lewm_hold_count", 0) != 0:
            raise RuntimeError("Sustained-success counter was not reset")
        t = time.monotonic()
        if label == "v10":
            ok, hit, actions = planners[label].run_episode(view, goal, axes, budget=BUDGET, seed=seed)
            steps = len(actions)
        else:
            result = planners[label].run_episode_v11(view, goal, axes, budget=BUDGET, seed=seed)
            ok, hit, steps = result["solved"], result["first_hit"], result["steps_executed"]
        if not (
            1 <= steps <= BUDGET and ((ok and hit == steps) or (not ok and steps == BUDGET and hit == 0))
        ):
            raise RuntimeError(f"Inconsistent {label} episode: {ok=} {hit=} {steps=}")
        row[label] = {
            "solved": bool(ok),
            "hit": int(hit),
            "steps": int(steps),
            "wall_s": round(time.monotonic() - t, 4),
        }
    return row


def schedule(n):
    """Shuffle within each seed and interleave seeds to avoid slices of sorted episodes."""
    rng = np.random.default_rng(314159)
    permutations = [rng.permutation(n) for _ in SEEDS]
    return [(s, int(ix[j])) for j in range(n) for s, ix in zip(SEEDS, permutations)]


def run_panel(a, task, mode, planners, protocols, metadata):
    from fiber.data import Archive
    from fiber.evaluate import close_env, make_env

    from .omni_v10_clear_lewm_strict import _configure_pair

    datasets, manifests, configs, runner = protocols
    dest = a.out / f"{mode}_{task}"
    dest.mkdir(exist_ok=True)
    db = Archive(task, root=a.data)
    panels = {}
    envs = {}
    fingerprints = {}
    try:
        for s in SEEDS:
            src = a.clear_repo / "manifests" / "v0.9" / task / f"{mode}-seed{s}-n100.json"
            panel = manifests.load_manifest(src)
            if len(panel["pairs"]) != 100:
                raise ValueError("Expected 100 manifest pairs")
            proto = configs.protocol_from_dict(panel["protocol"], strict=True)
            fp = panel["dataset"]["fingerprint"]
            test = datasets.file_sha256 if fp["kind"] == "file-sha256" else datasets.metadata_fingerprint
            if test(db.path) != fp["value"]:
                raise RuntimeError(f"{src}: data fingerprint mismatch")
            fingerprints[s] = digest(src.read_bytes())
            panels[s] = panel["pairs"]
            envs[s] = make_env(task)
            shim = SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=envs[s])]))
            runner._install_task_success(shim, task, proto)
        config = dict(metadata, task=task, mode=mode, manifests=fingerprints)
        run_hash = digest(json.dumps(config, sort_keys=True).encode())
        rows = []
        for ordinal, (s, i) in enumerate(schedule(a.max_pairs)):
            pair = panels[s][i]
            fname = dest / f"s{s}_{i:03}.json"
            info = dict(
                run_hash=run_hash,
                eval_seed=s,
                pair_idx=i,
                episode_id=int(pair["episode_id"]),
                start_row=int(pair["start_row"]),
                goal_row=int(pair["goal_row"]),
                planner_seed=10000 * s + i,
                v11_first=bool(ordinal % 2),
            )
            if fname.exists():
                row = json.loads(fname.read_text())
                if any(row[key] != val for key, val in info.items()):
                    raise ValueError(f"Refusing to mix incompatible results in {fname}")
            else:
                row = matched_pair(
                    db, envs[s], pair, info["planner_seed"], _configure_pair, planners, info["v11_first"]
                )
                row.update(info)
                save(fname, row)
            rows.append(row)
            if len(rows) <= 3 or len(rows) % 5 == 0 or len(rows) == len(SEEDS) * a.max_pairs:
                summary = compare(rows)
                full = len(rows) == len(SEEDS) * a.max_pairs
                save(
                    dest / "summary.json",
                    {
                        "config": config,
                        "run_hash": run_hash,
                        "complete": full,
                        "summary": summary,
                        "by_seed": {str(k): compare([r for r in rows if r["eval_seed"] == k]) for k in SEEDS},
                    },
                )
                print(f"{mode} {task} {len(rows)}/{len(SEEDS) * a.max_pairs} {summary}", flush=True)
                if len(rows) % 5 == 0:
                    yield len(rows)
    finally:
        for e in envs.values():
            close_env(e)
        db.close()


def main():
    import fcntl

    from fiberjepa import causal_planner, micro_horizon

    from . import omni_v10_clear_lewm_strict as v10
    from . import omni_v11_holistic_clear_micro_causal as v11

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v10_clear_excluded_s0.pt"))
    p.add_argument("--micro", type=Path, default=Path("models/multimodal/fiber_v11_micro_step_4dom_s0.pt"))
    p.add_argument("--clear-repo", type=Path, default=Path("scratch/CLEAR-LeWM"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-pairs", type=int, default=100)
    p.add_argument("--tasks", nargs="+", choices=("pusht", "cube"), default=["pusht", "cube"])
    p.add_argument("--modes", nargs="+", choices=("strict", "moderate"), default=["strict", "moderate"])
    a = p.parse_args()
    if not 1 <= a.max_pairs <= 100:
        p.error("--max-pairs must be in [1,100]")
    a.out.mkdir(parents=True, exist_ok=True)
    lock = (a.out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.25, dev.index)
    parts = v10._import_clear_lewm(a.clear_repo)
    omni, ssl, base_hash, _ = v10.load_world_module(a.ckpt, dev)
    ck = torch.load(a.micro, map_location="cpu", weights_only=True)
    if ck["base_sha256"] != base_hash:
        raise ValueError("Micro-step head and world model do not match")
    head = micro_horizon.MicroStepLatentHead(
        patch_dim=256, act_channels=8, hidden_dim=256, depth=3, grid_size=16
    )
    head.load_state_dict(ck["state"], strict=True)
    planners = {
        "v10": v10.ClearStrictShortHopPlanner(omni, ssl, sfa=None, graph=None, k_samples=192),
        "v11": v11.build_holistic_v11_planner(omni, ssl, head.to(dev).eval(), k_samples=192),
    }
    sources = [Path(m.__file__) for m in (v10, v11, micro_horizon, causal_planner, *parts)] + [Path(__file__)]
    metadata = {
        "base_sha256": base_hash,
        "micro_sha256": digest(a.micro.read_bytes()),
        "max_pairs": a.max_pairs,
        "budget": BUDGET,
        "candidates": 192,
        "rounds": 3,
        "sources": {x.name: digest(x.read_bytes()) for x in sources},
    }
    for mode in a.modes:
        import contextlib
        import itertools

        with contextlib.ExitStack() as stack:
            panels = [
                stack.enter_context(contextlib.closing(run_panel(a, task, mode, planners, parts, metadata)))
                for task in a.tasks
            ]
            for _ in itertools.zip_longest(*panels):
                pass
    print("Finished all requested paired panels", flush=True)


if __name__ == "__main__":
    main()
