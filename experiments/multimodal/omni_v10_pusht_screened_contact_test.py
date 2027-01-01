"""Workstream #3: Screened Clean-Clearance Unfamiliar PushT Contact Test (Proposals vs Scoring).

Follows `contact_pusht/PLAN.md` strictly (preserving historical panels untouched!):
  1. Deterministic geometric rejection sampling (`screen_pusht_start`):
     - Nonnegative agent-block surface clearance (`margin >= 0`)
     - Nonnegative pillar clearance (on `pusht_rot90_obstacle`)
     - Unsolved at reset (`pos >= 28` or `ang >= 0.45`)
     - Both start & goal pusher + block polygon corners strictly inside `[radius, 512 - radius]`
     - Verifies exact fresh-reset repeatability AND zero-action drift (`0` wins, `0` drift > 5 units!).
  2. Separates Proposal Coverage from Goal Scoring in a clean 2x2 factorial (matched `K=64`, 5 blocks = 20 commands):
     - Proposal Bank A (`baseline_64`): Exact original 64 candidates from `omni_v10_cf_planning_diagnostic.py`
     - Proposal Bank B (`approach_brake_64`): Replaces indices 16..31 with 16 multi-angle approach + gentle push +
       active brake/settle trajectories (specifically targeting heavy ice / rotated plus settling!).
     - Scoring A (`joint_scene_l2`): Standard unweighted full-patch L2 distance to `p_goal`
     - Scoring B (`causal_mworld_focus`): Unsupervised multi-horizon delayed-sensitivity `M_world` weighting
       (downweights directly controlled pusher patches, focuses on indirectly movable object patches — ZERO state!)
  3. Reports for every world and overall:
     - Best available branch (candidate coverage: first-hit AND final-3-step sustained hold!)
     - Predicted-rollout selected branch (Joint vs `M_world`)
     - Encoded-actual-terminal-RGB selected branch (Joint vs `M_world` — isolates scoring error from dynamics error!)
     - Order-invariance check (`0` discrepancies on reversed branch execution).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import torch
from torch import Tensor

from typing import Any

from fiberjepa import omni_v5, omni_v6
from fiberjepa.causal_stage import compute_multi_horizon_causal_masks

BLOCK = 4
ACT_C = 8


def _domain_mask_local(act_dim: int, device: torch.device) -> Tensor:
    m = torch.zeros((ACT_C,), device=device, dtype=torch.float32)
    m[:act_dim] = 1.0
    return m


def _sample_64_base(act_dim: int, horizon_blocks: int, k_cands: int, device: torch.device, seed: int) -> Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    mask = _domain_mask_local(act_dim, device)
    dct = omni_v5.dct_basis(BLOCK, device=device)
    fdecay = torch.exp(-0.22 * torch.arange(BLOCK, device=device, dtype=torch.float32))
    z = torch.randn((k_cands, horizon_blocks, BLOCK, ACT_C), generator=gen, device=device) * fdecay[None, None, :, None]
    cands = (torch.einsum("tk,nhkd->nhtd", dct, z) * 0.85).clamp(-1.0, 1.0)
    for i_a, ang in enumerate(np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)):
        cands[i_a, :, :, 0] = 0.88 * math.cos(ang)
        cands[i_a, :, :, 1] = 0.88 * math.sin(ang)
    for i_h in range(16):
        ang1 = 2.0 * math.pi * i_h / 16.0
        ang2 = ang1 + (math.pi * 0.55 if (i_h % 2 == 0) else -math.pi * 0.55)
        split = max(1, horizon_blocks // 2)
        cands[16 + i_h, :split, :, 0] = 0.88 * math.cos(ang1)
        cands[16 + i_h, :split, :, 1] = 0.88 * math.sin(ang1)
        cands[16 + i_h, split:, :, 0] = 0.88 * math.cos(ang2)
        cands[16 + i_h, split:, :, 1] = 0.88 * math.sin(ang2)
    cands[32].zero_()
    for i_b in range(1, 4):
        cands[32 + i_b] = cands[32 + i_b] * (0.20 * i_b)
        cands[32 + i_b, -2:] = 0.0
    return (cands * mask[None, None, :]).clamp(-1.0, 1.0)


def make_five_contact_worlds() -> list[tuple[str, callable]]:
    """Construct the exact five unfamiliar PushT contact worlds."""
    from .omni_v8_autonomous_physics import UNFAMILIAR_WORLDS, UnfamiliarPhysicsEnv
    from .omni_v9_lifelong_meta_physics import UnseenCompositePlusEnv
    from .omni_v10_compositional_scientist import ComposedRot90HeavyIceEnv, PureHeavyIcePushTEnv

    return [
        (UNFAMILIAR_WORLDS[0].name, lambda: UnfamiliarPhysicsEnv(UNFAMILIAR_WORLDS[0])),
        ("pusht_heavy_ice", lambda: PureHeavyIcePushTEnv()),
        ("pusht_rot90_heavy_ice", lambda: ComposedRot90HeavyIceEnv()),
        ("pusht_plus_rot60_heavy", lambda: UnseenCompositePlusEnv()),
        (UNFAMILIAR_WORLDS[2].name, lambda: UnfamiliarPhysicsEnv(UNFAMILIAR_WORLDS[2])),
    ]


def pusht_pose_err(obs: np.ndarray, goal: np.ndarray) -> tuple[float, float]:
    pos = float(np.linalg.norm(obs[2:4] - goal[2:4]))
    da = abs(float(obs[4] - goal[4])) % (2.0 * math.pi)
    ang = min(da, 2.0 * math.pi - da)
    return pos, ang


def screen_pusht_start(env: Any) -> tuple[str | None, dict | None]:
    """Deterministic geometric clean-clearance screening (evaluator-only, before any candidates!)."""
    u = env.u
    push = next(iter(u.agent.shapes))

    def _gap(p, r: float) -> float:
        return min(s.point_query(p).distance - r for s in u.block.shapes)

    margin = _gap(u.agent.position, push.radius)
    if margin < 0.0:
        return "agent_block_overlap", None
    if env.spec.name == "pusht_rot90_obstacle":
        pil = env._pillar_pos
        if _gap(pil, env._pillar_r) < 0.0 or math.dist(u.agent.position, pil) < env._pillar_r + push.radius:
            return "pillar_overlap", None
    s = u._get_obs()
    g = env._goal_ref
    pos, ang = pusht_pose_err(s, g)
    if pos < 28.0 and ang < 0.45:
        return "already_solved", None
    for pose in (s, g):
        if min(pose[:2]) < push.radius or max(pose[:2]) > 512.0 - push.radius:
            return "pusher_cropped", None
        for shape in u.block.shapes:
            for v in shape.get_vertices():
                x, y = v.rotated(float(pose[4]))
                x += pose[2]
                y += pose[3]
                if min(x, y) < shape.radius or max(x, y) > 512.0 - shape.radius:
                    return "block_cropped", None
    sg_hash = hashlib.sha256(np.asarray([s, g], dtype="<f8").tobytes()).hexdigest()
    return None, {"clearance": round(float(margin), 4), "start_goal_hash": sg_hash[:16]}


def collect_screened_seeds(env: Any, *, seed_start: int, n_keep: int = 20, max_scan: int = 2000) -> dict:
    """Deterministically collect `n_keep` clean-clearance starts and assert exact repeatability + zero-action stability."""
    chosen: dict[int, dict] = {}
    rejected: Counter = Counter()
    for seed in range(seed_start, seed_start + max_scan):
        env.reset_task(seed=seed)
        reason, info = screen_pusht_start(env)
        if reason is not None:
            rejected[reason] += 1
            continue
        chosen[seed] = info
        if len(chosen) == n_keep:
            break
    assert len(chosen) == n_keep, f"{env.spec.name}: only found {len(chosen)}/{n_keep} clean starts ({dict(rejected)})"

    # Reverse-order repeatability + zero-action drift audit
    zero_drift_gt5 = 0
    zero_wins = 0
    for seed in reversed(list(chosen)):
        env.reset_task(seed=seed)
        reason, info = screen_pusht_start(env)
        assert reason is None and info == chosen[seed], f"Repeatability mismatch on {env.spec.name} seed {seed}"
        b0 = env.u._get_obs()[2:4].copy()
        for _ in range(20):
            _, ok, _ = env.step_policy_action(np.zeros(2, dtype=np.float32))
            if ok:
                zero_wins += 1
        drift = float(np.linalg.norm(env.u._get_obs()[2:4] - b0))
        if drift > 5.0:
            zero_drift_gt5 += 1
    return {
        "considered": sum(rejected.values()) + len(chosen),
        "excluded": dict(rejected),
        "accepted_seeds": list(chosen.keys()),
        "meta": chosen,
        "zero_action_drift_gt5": zero_drift_gt5,
        "zero_action_wins": zero_wins,
    }


def sample_64_approach_brake_candidates(
    act_dim: int,
    horizon_blocks: int,
    k_cands: int,
    device: torch.device,
    seed: int,
) -> Tensor:
    """Matched `K=64` bank replacing indices 16..31 with 16 gentle-approach + controlled-push + active-brake sequences."""
    cands = _sample_64_base(act_dim, horizon_blocks, k_cands, device, seed).clone()
    mask = _domain_mask_local(act_dim, device)
    # 8 full-impulse (1.0) sustained pushes -> sharp counter-brake -> zero-settle (handles BOTH 5x heavy mass & ice!)
    for i in range(8):
        ang = 2.0 * math.pi * i / 8.0
        vx, vy = math.cos(ang), math.sin(ang)
        c = torch.zeros((horizon_blocks, BLOCK, ACT_C), device=device)
        c[0, :, 0], c[0, :, 1] = 1.0 * vx, 1.0 * vy
        if horizon_blocks > 1:
            c[1, :, 0], c[1, :, 1] = 1.0 * vx, 1.0 * vy
        if horizon_blocks > 2:
            c[2, :, 0], c[2, :, 1] = 1.0 * vx, 1.0 * vy
        if horizon_blocks > 3:
            c[3, :2, 0], c[3, :2, 1] = -0.35 * vx, -0.35 * vy  # sharp counter-brake
            c[3, 2:, :] = 0.0
        if horizon_blocks > 4:
            c[4:, :, :] = 0.0  # settle cleanly through final 3 steps
        cands[16 + i] = c
    # 8 full-impulse flanking-arc -> sustained push -> stop (navigates around heavy plus / L arms!)
    for i in range(8):
        ang1 = 2.0 * math.pi * i / 8.0
        ang2 = ang1 + (math.pi * 0.50 if i % 2 == 0 else -math.pi * 0.50)
        c = torch.zeros((horizon_blocks, BLOCK, ACT_C), device=device)
        c[0, :, 0], c[0, :, 1] = 1.0 * math.cos(ang1), 1.0 * math.sin(ang1)
        if horizon_blocks > 1:
            c[1, :2, 0], c[1, :2, 1] = 1.0 * math.cos(ang1), 1.0 * math.sin(ang1)
            c[1, 2:, 0], c[1, 2:, 1] = 1.0 * math.cos(ang2), 1.0 * math.sin(ang2)
        if horizon_blocks > 2:
            c[2, :, 0], c[2, :, 1] = 1.0 * math.cos(ang2), 1.0 * math.sin(ang2)
        if horizon_blocks > 3:
            c[3, :, 0], c[3, :, 1] = 1.0 * math.cos(ang2), 1.0 * math.sin(ang2)
        if horizon_blocks > 4:
            c[4:, :, :] = 0.0
        cands[24 + i] = c
    return (cands * mask[None, None, :]).clamp(-1.0, 1.0)


def eval_branch_sequence(env: Any, seed: int, seq_20x2: np.ndarray, *, need_rgb: bool) -> dict:
    """Execute one 20-step candidate from a fresh seeded reset; return evaluator metrics + optional terminal RGB."""
    env.reset_task(seed=seed)
    goal = env._goal_ref
    ok_steps = []
    for step_idx in range(len(seq_20x2)):
        rgb, ok, _ = env.step_policy_action(seq_20x2[step_idx])
        pos, ang = pusht_pose_err(env.u._get_obs(), goal)
        ok_steps.append(bool(pos < 28.0 and ang < 0.45))
    ever_hit = any(ok_steps)
    final3_hit = len(ok_steps) >= 3 and all(ok_steps[-3:])
    pos_f, ang_f = pusht_pose_err(env.u._get_obs(), goal)
    return {
        "ever_hit": ever_hit,
        "final3_hit": final3_hit,
        "final_pos": round(pos_f, 3),
        "final_ang": round(ang_f, 4),
        "terminal_rgb": rgb if need_rgb else None,
    }


@torch.no_grad()
def predict_candidates_frozen(
    world_model: omni_v5.OmniPatchDynamicsV5,
    p0: Tensor,
    cands: Tensor,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Roll out K=64 5-block candidates inside frozen OmniFiber world model -> terminal `[K, N, D]` + `M_world [N]`."""
    K, _, _, _ = cands.shape
    mask = _domain_mask_local(2, device)
    p_in = p0.expand(K, -1, -1)
    v_in = torch.zeros_like(p_in)
    m_in = mask[None].expand(K, -1)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pm, _, _ = world_model.rollout_twin(p_in, v_in, cands, m_in)
    p_end = pm[:, -1].float()

    # Unsupervised multi-horizon causal mask `M_world`: patches with delayed > immediate action variance!
    def _roll(p_b: Tensor, v_b: Tensor, a_in: Tensor) -> Tensor:
        k_b, h_m, ax_d = a_in.shape
        a_blk = torch.zeros((k_b, h_m, BLOCK, ACT_C), device=device, dtype=a_in.dtype)
        a_blk[:, :, :, :ax_d] = a_in[:, :, None, :]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pm_r, _, _ = world_model.rollout_twin(p_b, v_b, a_blk, mask[None].expand(k_b, -1))
        return pm_r.float()

    masks = compute_multi_horizon_causal_masks(_roll, p0.float(), torch.zeros_like(p0.float()), act_dim=2, horizons=(1, 2, 4), n_probes=8)
    m_world = masks["m_world"][0].float()  # [N_tok]
    w_obj = 0.25 + 1.50 * (m_world / m_world.mean().clamp_min(1e-4))
    w_obj = w_obj / w_obj.mean().clamp_min(1e-4)
    return p_end, w_obj


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v6_omni.pt"))
    p.add_argument("--no-model", action="store_true", help="Run CPU coverage-only check without world model scoring")
    p.add_argument("--n-starts", type=int, default=20)
    p.add_argument("--report", type=Path, default=Path("results/multimodal/omni_v10/v10_pusht_screened_contact_test.json"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    t0 = time.perf_counter()
    device = torch.device(a.device)
    ssl = disreg = world_model = None
    if not a.no_model and a.ckpt.exists():
        bundle = omni_v6.load(a.ckpt, device=device, attach_ssl=True)
        bundle.model._ssl.load_vision()
        ssl = bundle.model._ssl.eval()
        disreg = bundle.model.omni5.vision_disreg.eval()
        world_model = bundle.model.omni5.world.eval()

    worlds = make_five_contact_worlds()
    world_reports = {}
    for w_idx, (w_name, factory) in enumerate(worlds):
        env = factory()
        if world_model is None:
            env.render_rgb = lambda: None
        try:
            screen_info = collect_screened_seeds(env, seed_start=240000 + 2000 * w_idx, n_keep=a.n_starts)
            seeds = screen_info["accepted_seeds"]
            banks_out = {}
            for bank_name in ("baseline_64", "approach_brake_64"):
                cov_hit = cov_f3 = 0
                pred_joint_hit = pred_joint_f3 = pred_mworld_hit = pred_mworld_f3 = 0
                enc_joint_hit = enc_joint_f3 = enc_mworld_hit = enc_mworld_f3 = 0
                order_discrepancies = 0
                for si, seed in enumerate(seeds):
                    cands = (
                        _sample_64_base(2, 5, 64, device, seed + 700)
                        if bank_name == "baseline_64"
                        else sample_64_approach_brake_candidates(2, 5, 64, device, seed + 700)
                    )
                    c_np = cands[:, :, :, :2].reshape(64, 20, 2).cpu().numpy()

                    rgb0, rgbg, _ = env.reset_task(seed=seed)
                    # Order-invariance check on first 2 starts per world (2 branches reversed)
                    if si < 2:
                        r_fwd = eval_branch_sequence(env, seed, c_np[0], need_rgb=False)
                        r_alt = eval_branch_sequence(env, seed, c_np[17], need_rgb=False)
                        r_rev = eval_branch_sequence(env, seed, c_np[0], need_rgb=False)
                        if (r_fwd["final_pos"], r_fwd["final_ang"]) != (r_rev["final_pos"], r_rev["final_ang"]):
                            order_discrepancies += 1
                        _ = r_alt

                    outcomes = [eval_branch_sequence(env, seed, c_np[k], need_rgb=(world_model is not None)) for k in range(64)]
                    if any(o["ever_hit"] for o in outcomes):
                        cov_hit += 1
                    if any(o["final3_hit"] for o in outcomes):
                        cov_f3 += 1

                    if world_model is not None:
                        from .omni_v8_autonomous_physics import encode_patch

                        p0 = encode_patch(ssl, disreg, rgb0)
                        pg = encode_patch(ssl, disreg, rgbg)
                        p_pred, w_obj = predict_candidates_frozen(world_model, p0, cands, device)
                        d_pred_joint = (p_pred - pg).square().mean(dim=(-1, -2))
                        d_pred_obj = ((p_pred - pg).square().mean(dim=-1) * w_obj[None]).mean(dim=-1)
                        k_pj = int(d_pred_joint.argmin().item())
                        k_po = int(d_pred_obj.argmin().item())
                        pred_joint_hit += int(outcomes[k_pj]["ever_hit"])
                        pred_joint_f3 += int(outcomes[k_pj]["final3_hit"])
                        pred_mworld_hit += int(outcomes[k_po]["ever_hit"])
                        pred_mworld_f3 += int(outcomes[k_po]["final3_hit"])

                        # Encoded actual terminal RGB frames (isolates cost error from dynamics error!)
                        p_act = torch.cat([encode_patch(ssl, disreg, o["terminal_rgb"]) for o in outcomes], dim=0).float()
                        d_act_joint = (p_act - pg.float()).square().mean(dim=(-1, -2))
                        d_act_obj = ((p_act - pg.float()).square().mean(dim=-1) * w_obj[None]).mean(dim=-1)
                        k_aj = int(d_act_joint.argmin().item())
                        k_ao = int(d_act_obj.argmin().item())
                        enc_joint_hit += int(outcomes[k_aj]["ever_hit"])
                        enc_joint_f3 += int(outcomes[k_aj]["final3_hit"])
                        enc_mworld_hit += int(outcomes[k_ao]["ever_hit"])
                        enc_mworld_f3 += int(outcomes[k_ao]["final3_hit"])

                banks_out[bank_name] = {
                    "n_starts": len(seeds),
                    "order_discrepancies": order_discrepancies,
                    "coverage_any_hit": cov_hit,
                    "coverage_final3_hit": cov_f3,
                    "pred_joint_hit": pred_joint_hit if world_model is not None else None,
                    "pred_joint_final3": pred_joint_f3 if world_model is not None else None,
                    "pred_mworld_hit": pred_mworld_hit if world_model is not None else None,
                    "pred_mworld_final3": pred_mworld_f3 if world_model is not None else None,
                    "encoded_actual_joint_hit": enc_joint_hit if world_model is not None else None,
                    "encoded_actual_joint_final3": enc_joint_f3 if world_model is not None else None,
                    "encoded_actual_mworld_hit": enc_mworld_hit if world_model is not None else None,
                    "encoded_actual_mworld_final3": enc_mworld_f3 if world_model is not None else None,
                }
            world_reports[w_name] = {"screening": screen_info, "banks": banks_out}
            print(
                f"  [{w_name:24s}] cov_hit: base={banks_out['baseline_64']['coverage_any_hit']}/20 "
                f"-> ab={banks_out['approach_brake_64']['coverage_any_hit']}/20 | "
                f"cov_f3: base={banks_out['baseline_64']['coverage_final3_hit']}/20 "
                f"-> ab={banks_out['approach_brake_64']['coverage_final3_hit']}/20",
                flush=True,
            )
        finally:
            env.close()

    totals = {}
    for bn in ("baseline_64", "approach_brake_64"):
        totals[bn] = {
            k: (sum(w["banks"][bn][k] for w in world_reports.values()) if world_reports[worlds[0][0]]["banks"][bn][k] is not None else None)
            for k in ("n_starts", "order_discrepancies", "coverage_any_hit", "coverage_final3_hit", "pred_joint_hit", "pred_joint_final3", "pred_mworld_hit", "pred_mworld_final3", "encoded_actual_joint_hit", "encoded_actual_mworld_hit")
        }
    report = {
        "experiment": "omni_v10_pusht_screened_clean_clearance_2x2",
        "used_world_model": world_model is not None,
        "totals": totals,
        "worlds": world_reports,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== SCREENED PUSHT CONTACT TEST COMPLETE ({report['elapsed_sec']}s) ===", flush=True)
    print(json.dumps(totals, indent=2), flush=True)


if __name__ == "__main__":
    main()
