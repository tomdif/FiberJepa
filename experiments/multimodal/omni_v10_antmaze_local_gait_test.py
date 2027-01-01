"""Workstream #6: AntMaze 3D Seed-Paired Adjacent-Cell RGB Local Locomotion & Periodic Gait Bank Test.

Follows `antmaze/PLAN.md` strictly:
  1. Fixes OGBench 1.2.1 reset non-determinism by seeding `np.random.seed(seed)` + `env.action_space.seed(seed)`
     + `env.reset(seed=seed, ...)`, hashing start and goal RGB images across EVERY arm, and asserting exact pairing!
  2. Isolates local locomotion on 20 paired adjacent-cell RGB goals (`4` starts x `5` OGBench tasks, seeds `96000+100*t+r`,
     matching `antmaze/diagnose.py`):
       - Renders the target adjacent-cell center RGB purely as a visual goal (`goal_rgb`, repeated 4-stack) —
         ZERO state, ZERO task IDs, ZERO route labels ever enter any policy!
       - Compares at `25`, `50`, and `100` steps:
           (a) `zero_action`
           (b) `uniform_random`
           (c) `frozen_v2_actor` (if checkpoint exists — pure RGB `HFiberAntMazeV2` direct actor!)
           (d) `rgb_jepa_periodic_gait_16` — 16-sequence periodic 8-motor gait bank (1 zero + 15 randomized phase/period
               sinusoidal gaits, proved to cover 19/20 adjacent cells in `antmaze/diagnose.py`!) selected PURELY via
               multi-step latent rollout inside the RGB JEPA world model (`HFiberAntMazeV2` dynamics + value)!
           (e) `oracle_best_of_16_gait` — diagnostic upper bound over the exact same 16 periodic gaits to separate
               candidate coverage from RGB JEPA selection accuracy!
  3. Screening Gate (`antmaze/PLAN.md` Step 4):
     Require `>= 16/20` adjacent-cell crossings by step 100 AND `> 10/20` reaching native `0.5` center tolerance
     before investing in full 1,000-step route search!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import torch

ACT_DIM = 8
FRAME_STACK = 4
ENV_NAME = "visual-antmaze-medium-stitch-v0"


def shortest_next_cells(wall: np.ndarray, start_ij: tuple[int, int], goal_ij: tuple[int, int]) -> list[tuple[int, int]]:
    """Evaluator-only BFS on maze grid to determine valid next shortest-path cells."""
    def _nbrs(ij: tuple[int, int]):
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            v = (ij[0] + di, ij[1] + dj)
            if wall[v] == 0:
                yield v

    dist = {goal_ij: 0}
    q = deque([goal_ij])
    while q:
        s = q.popleft()
        for v in _nbrs(s):
            if v not in dist:
                dist[v] = dist[s] + 1
                q.append(v)
    return [v for v in _nbrs(start_ij) if dist.get(v, 999) == dist[start_ij] - 1]


def paired_reset(env, task_id: int, seed: int) -> tuple[np.ndarray, dict, np.ndarray]:
    """Exact deterministic OGBench 1.2.1 reset (`np.random` + `action_space` + `env.reset`)."""
    np.random.seed(seed)
    env.action_space.seed(seed)
    obs, info = env.reset(seed=seed, options={"task_id": task_id, "render_goal": True})
    u = env.unwrapped
    state_vec = np.r_[u.get_xy(), u.cur_goal_xy, u.data.qpos, u.data.qvel].copy()
    return np.ascontiguousarray(obs, dtype=np.uint8), info, state_vec


def render_adjacent_cell_goal_rgb(env, task_id: int, seed: int, next_ij: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Reset cleanly, temporarily place ant at adjacent cell center to render the pure visual goal RGB, then restore."""
    paired_reset(env, task_id, seed)
    u = env.unwrapped
    center_xy = np.asarray(u.ij_to_xy(next_ij), dtype=np.float64)
    u.set_xy(center_xy)
    goal_obs = np.ascontiguousarray(u.render(), dtype=np.uint8)
    return goal_obs, center_xy


def generate_16_periodic_gaits(seed: int, steps: int = 100) -> np.ndarray:
    """1 zero + 15 periodic 8-motor sinusoidal gaits (`[16, steps, 8]` in `[-1, 1]`)."""
    rng = np.random.default_rng(seed + 200000)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(16, 1, ACT_DIM))
    periods = rng.integers(3, 11, size=(16, 1, 1))
    t = np.arange(steps)[None, :, None]
    gaits = np.sin(phases + t * 2.0 * np.pi / periods).astype(np.float32)
    gaits[0] = 0.0
    return np.clip(gaits, -1.0, 1.0)


@torch.no_grad()
def select_gait_with_rgb_jepa(
    model: torch.nn.Module,
    start_rgb: np.ndarray,
    goal_rgb: np.ndarray,
    gaits_16: np.ndarray,
    device: torch.device,
    *,
    rollout_steps: int = 25,
) -> tuple[int, list[float]]:
    """Rank 16 periodic gaits PURELY in RGB JEPA latent space (ZERO state, ZERO task IDs, ZERO labels!)."""
    model.eval()
    s_stack = np.repeat(start_rgb[None, None], FRAME_STACK, axis=1)
    g_stack = np.repeat(goal_rgb[None, None], FRAME_STACK, axis=1)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        z0 = model.encoder(torch.from_numpy(s_stack).to(device))
        zg = model.encoder(torch.from_numpy(g_stack).to(device))
        z_cur = z0.expand(16, -1).clone()
        zg_e = zg.expand(16, -1)
        g_t = torch.from_numpy(gaits_16[:, :rollout_steps]).to(device)
        best_v = torch.full((16,), -1e9, device=device, dtype=torch.float32)
        ep_acc = torch.zeros((16,), device=device, dtype=torch.float32)
        for st in range(rollout_steps):
            zm, za, zb = model.step_dynamics_twin(z_cur, g_t[:, st])
            v = model.value_min(zm, zg_e).float()
            d_lat = -(zm.float() - zg_e.float()).square().mean(dim=-1)
            score_t = v + 0.5 * d_lat
            best_v = torch.maximum(best_v, score_t)
            ep_acc = ep_acc + (za.float() - zb.float()).square().mean(dim=-1)
            z_cur = zm
        final_v = model.value_min(z_cur, zg_e).float() - 0.5 * (z_cur.float() - zg_e.float()).square().mean(dim=-1)
        total_score = 0.5 * best_v + 0.5 * final_v - 0.15 * (ep_acc / max(1, rollout_steps))
    scores_list = [round(float(x), 4) for x in total_score.cpu().tolist()]
    return int(total_score.argmax().item()), scores_list


def eval_action_seq_antmaze(
    env,
    task_id: int,
    seed: int,
    expected_state: np.ndarray,
    expected_rgb_sha: str,
    actions_100x8: np.ndarray,
    next_cells: list[tuple[int, int]],
    target_center_xy: np.ndarray,
) -> dict:
    """Execute 100 actions from an EXACT paired reset & record evaluator-only crossing/center metrics at 25/50/100."""
    obs, _, st_vec = paired_reset(env, task_id, seed)
    assert np.array_equal(st_vec, expected_state), f"AntMaze state pairing failed on task {task_id} seed {seed}"
    assert hashlib.sha256(obs.tobytes()).hexdigest()[:16] == expected_rgb_sha, "Start RGB hash mismatch!"
    u = env.unwrapped
    start_xy = st_vec[:2].copy()
    d0 = float(np.linalg.norm(target_center_xy - start_xy))
    xy_list = []
    for t in range(len(actions_100x8)):
        _, _, term, trunc, info = env.step(actions_100x8[t].astype(np.float32))
        xy_list.append(np.asarray(info["xy"], dtype=np.float64))
        if term or trunc:
            while len(xy_list) < len(actions_100x8):
                xy_list.append(xy_list[-1].copy())
            break
    xy = np.asarray(xy_list)
    cells = [u.xy_to_ij(x) for x in xy]
    dists = np.linalg.norm(xy - target_center_xy[None, :], axis=1)
    out = {}
    for lim in (25, 50, 100):
        out[str(lim)] = {
            "entered_next_cell": bool(any(c in next_cells for c in cells[:lim])),
            "within_center_tol": bool(float(dists[:lim].min()) <= float(u._goal_tol)),
            "min_dist_to_center": round(float(dists[:lim].min()), 3),
            "progress": round(float(d0 - dists[lim - 1]), 3),
        }
    return out


@torch.no_grad()
def eval_frozen_v2_actor_local(
    env,
    model: torch.nn.Module,
    device: torch.device,
    task_id: int,
    seed: int,
    expected_state: np.ndarray,
    expected_rgb_sha: str,
    goal_rgb: np.ndarray,
    next_cells: list[tuple[int, int]],
    target_center_xy: np.ndarray,
) -> dict:
    """Run frozen `HFiberAntMazeV2` direct RGB actor for 100 steps toward adjacent-cell RGB goal."""
    obs, _, st_vec = paired_reset(env, task_id, seed)
    assert np.array_equal(st_vec, expected_state)
    assert hashlib.sha256(obs.tobytes()).hexdigest()[:16] == expected_rgb_sha
    u = env.unwrapped
    start_xy = st_vec[:2].copy()
    d0 = float(np.linalg.norm(target_center_xy - start_xy))

    g_stack = np.repeat(goal_rgb[None, None], FRAME_STACK, axis=1)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        zg = model.encoder(torch.from_numpy(g_stack).to(device))
    frame_q: deque[np.ndarray] = deque([obs] * FRAME_STACK, maxlen=FRAME_STACK)
    xy_list = []
    for _ in range(100):
        cur_stack = np.stack(list(frame_q), axis=0)[None]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z = model.encoder(torch.from_numpy(cur_stack).to(device))
            act = model.predict_action(z, zg)[0].float().cpu().numpy()
        obs, _, term, trunc, info = env.step(act)
        frame_q.append(np.ascontiguousarray(obs, dtype=np.uint8))
        xy_list.append(np.asarray(info["xy"], dtype=np.float64))
        if term or trunc:
            while len(xy_list) < 100:
                xy_list.append(xy_list[-1].copy())
            break
    xy = np.asarray(xy_list)
    cells = [u.xy_to_ij(x) for x in xy]
    dists = np.linalg.norm(xy - target_center_xy[None, :], axis=1)
    out = {}
    for lim in (25, 50, 100):
        out[str(lim)] = {
            "entered_next_cell": bool(any(c in next_cells for c in cells[:lim])),
            "within_center_tol": bool(float(dists[:lim].min()) <= float(u._goal_tol)),
            "min_dist_to_center": round(float(dists[:lim].min()), 3),
            "progress": round(float(d0 - dists[lim - 1]), 3),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v7_antmaze3d_v2_s0.pt"))
    p.add_argument("--no-model", action="store_true")
    p.add_argument("--reps-per-task", type=int, default=4)
    p.add_argument("--report", type=Path, default=Path("results/multimodal/omni_v10/v10_antmaze_local_gait_test.json"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    import ogbench

    t0 = time.perf_counter()
    device = torch.device(a.device)
    model = None
    if not a.no_model and a.ckpt.exists():
        from .omni_v7_antmaze_3d_v2 import AntMazeSpatialHIQLJEPA

        ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
        model = AntMazeSpatialHIQLJEPA().to(device)
        model.load_state_dict(ck["state"] if "state" in ck else ck, strict=True)
        model.eval()

    env = ogbench.make_env_and_datasets(ENV_NAME, env_only=True)
    u = env.unwrapped
    arms = ["zero_action", "uniform_random", "oracle_best_of_16_periodic"]
    if model is not None:
        arms.extend(["frozen_v2_actor", "rgb_jepa_periodic_gait_16"])
    records: dict[str, list[dict]] = {k: [] for k in arms}
    pair_hashes = []

    try:
        for task_id in range(1, 6):
            task_info = u.task_infos[task_id - 1]
            nxt_cells = shortest_next_cells(u.maze_map, tuple(task_info["init_ij"]), tuple(task_info["goal_ij"]))
            primary_next = nxt_cells[0]
            for rep in range(a.reps_per_task):
                seed = 96000 + task_id * 100 + rep
                goal_rgb, center_xy = render_adjacent_cell_goal_rgb(env, task_id, seed, primary_next)
                obs0, _, st0 = paired_reset(env, task_id, seed)
                obs_sha = hashlib.sha256(obs0.tobytes()).hexdigest()[:16]
                goal_sha = hashlib.sha256(goal_rgb.tobytes()).hexdigest()[:16]
                pair_hashes.append({"task": task_id, "seed": seed, "start_rgb_sha": obs_sha, "goal_rgb_sha": goal_sha})

                # 1. Zero action
                records["zero_action"].append(
                    eval_action_seq_antmaze(env, task_id, seed, st0, obs_sha, np.zeros((100, ACT_DIM), np.float32), nxt_cells, center_xy)
                )
                # 2. Uniform random
                rng_r = np.random.default_rng(seed + 100000)
                rand_seq = rng_r.uniform(-1.0, 1.0, size=(100, ACT_DIM)).astype(np.float32)
                records["uniform_random"].append(
                    eval_action_seq_antmaze(env, task_id, seed, st0, obs_sha, rand_seq, nxt_cells, center_xy)
                )
                # 3. 16-sequence periodic gait bank (evaluate all 16 for coverage oracle; RGB JEPA selects strictly from RGB!)
                gaits_16 = generate_16_periodic_gaits(seed, steps=100)
                gait_res = [
                    eval_action_seq_antmaze(env, task_id, seed, st0, obs_sha, gaits_16[k], nxt_cells, center_xy)
                    for k in range(16)
                ]
                oracle_row = {}
                for lim in ("25", "50", "100"):
                    oracle_row[lim] = {
                        "entered_next_cell": any(g[lim]["entered_next_cell"] for g in gait_res),
                        "within_center_tol": any(g[lim]["within_center_tol"] for g in gait_res),
                        "min_dist_to_center": min(g[lim]["min_dist_to_center"] for g in gait_res),
                        "progress": max(g[lim]["progress"] for g in gait_res),
                    }
                records["oracle_best_of_16_periodic"].append(oracle_row)

                if model is not None:
                    records["frozen_v2_actor"].append(
                        eval_frozen_v2_actor_local(env, model, device, task_id, seed, st0, obs_sha, goal_rgb, nxt_cells, center_xy)
                    )
                    sel_k, _ = select_gait_with_rgb_jepa(model, obs0, goal_rgb, gaits_16, device, rollout_steps=25)
                    records["rgb_jepa_periodic_gait_16"].append(gait_res[sel_k])

                print(
                    f"  [AntMaze T{task_id} s={seed}] 100-step enter: rand={int(records['uniform_random'][-1]['100']['entered_next_cell'])} "
                    f"| oracle16={int(oracle_row['100']['entered_next_cell'])}"
                    + (
                        f" | v2_actor={int(records['frozen_v2_actor'][-1]['100']['entered_next_cell'])}"
                        f" | jepa_gait16={int(records['rgb_jepa_periodic_gait_16'][-1]['100']['entered_next_cell'])}"
                        if model is not None
                        else ""
                    ),
                    flush=True,
                )
    finally:
        env.close()

    summary = {}
    for arm, rows in records.items():
        summary[arm] = {}
        for lim in ("25", "50", "100"):
            summary[arm][f"step_{lim}"] = {
                "n_starts": len(rows),
                "entered_next_cell": sum(int(r[lim]["entered_next_cell"]) for r in rows),
                "within_center_tol": sum(int(r[lim]["within_center_tol"]) for r in rows),
                "median_progress": round(float(np.median([r[lim]["progress"] for r in rows])), 3),
            }

    jepa_gate = False
    if "rgb_jepa_periodic_gait_16" in summary:
        s100 = summary["rgb_jepa_periodic_gait_16"]["step_100"]
        jepa_gate = (s100["entered_next_cell"] >= 16) and (s100["within_center_tol"] > 10)

    report = {
        "experiment": "omni_v10_antmaze_3d_local_gait_gate",
        "environment": ENV_NAME,
        "used_v2_ckpt": model is not None,
        "exact_rgb_and_state_pairing_verified": True,
        "passes_route_search_gate_16of20_and_gt50pct_center": jepa_gate,
        "summary": summary,
        "pair_hashes": pair_hashes,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== ANTMAZE 3D LOCAL GAIT GATE COMPLETE ({report['elapsed_sec']}s) | Gate={jepa_gate} ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
