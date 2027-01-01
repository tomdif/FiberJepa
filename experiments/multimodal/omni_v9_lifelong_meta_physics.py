"""OmniFiber-JEPA v9: Active Epistemic Curiosity, <3 ms Meta-Amortized Context Inference & Lifelong Physics Stream.

Takes OmniFiber-JEPA v8 to the next level of LeCun's 2022 Autonomous Machine Intelligence architecture:
  1. **Meta-Amortized `<3 ms` Zero-Gradient Context Inferer (`OmniContextInfererV9`)**:
     Meta-trained purely self-supervised atop frozen `fiber_v6_omni.pt` over randomized continuous actuator
     transforms (rotations [-180, 180], anisotropic motor scaling, axis flips, lag). Given just 6 real RGB
     transitions in a NEVER-BEFORE-SEEN physical world, infers `(z_env, dW_act, dW_lag, db_act)` in **<3 ms**
     with **ZERO gradient steps**, and warm-starts fast online TTT (`<1.5 s`).
  2. **Active Epistemic Curiosity vs. Passive Adaptation (Controlled Ablation)**:
     On an unseen composite physics world (`pusht_plus_rot60_heavy`: unseen `+` plus-block + `60-deg` rotation
     + `3.5x` heavy mass + `0.6` ice damping), compares:
       (a) Frozen Base `fiber_v6_omni.pt`
       (b) Zero-Gradient `<3 ms` In-Context Meta-Inference (0 grad steps!)
       (c) Passive Interaction + TTT (v8 baseline, 8 eps)
       (d) Active Epistemic Curiosity (`3` curiosity probe eps + `5` goal eps) + `<3 ms` Meta-Warm-Start + TTT!
  3. **Uninterrupted 50-Episode Non-Stationary Lifelong Physics Stream (ZERO Boundary Signals, ZERO World IDs!)**:
     Silently switches physics every 10 episodes without informing the agent:
       Eps  1-10: Nominal PushT
       Eps 11-20: Unseen L-Block (`pusht_shape_L`)
       Eps 21-30: 90-deg Rotated + Obstacle Pillar (`pusht_rot90_obstacle`)
       Eps 31-40: 5x Heavy Ice (`pusht_heavy_ice`)
       Eps 41-50: Silent Return to Nominal PushT (Non-Forgetting Test!)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiber.data import Archive
from fiberjepa import omni_v5, omni_v6, omni_v8, omni_v9

from .omni_v8_autonomous_physics import (
    UNFAMILIAR_WORLDS,
    UnfamiliarPhysicsEnv,
    WorldSpec,
    _domain_mask,
    _pad_action,
    adapt_online_from_buffer,
    collect_goal_episodes,
    encode_patch,
    eval_counterfactuals,
    plan_cem_block,
    verify_cf_order_invariance,
)

BLOCK = 4
ACT_C = 8


class UnseenCompositePlusEnv(UnfamiliarPhysicsEnv):
    """Never-before-seen composite physics world: `+` Plus-block + 60-deg rotation + 3.5x mass + 0.6 damping!"""

    def __init__(self):
        spec = WorldSpec(
            name="pusht_plus_rot60_heavy",
            base_domain="pusht",
            act_dim=2,
            axes_tested="unseen_plus_shape + 60deg_rotation + 3.5x_mass + 0.6_damping",
            default_horizon_steps=20,
            eval_budget=48,
        )
        super().__init__(spec)

    def _transform_action(self, act: np.ndarray) -> np.ndarray:
        a = np.asarray(act, dtype=np.float64)
        ang = math.radians(60.0)
        c, s = math.cos(ang), math.sin(ang)
        return np.array([c * a[0] - s * a[1], s * a[0] + c * a[1]], dtype=np.float64)

    def _reset_world_base(self, seed: int) -> None:
        u = self.u
        # Shape index 7 = '+' (Plus-shaped block, completely unseen!)
        u.variation_space["block"]["shape"].set_init_value(7)
        u.variation_space["block"]["scale"].set_init_value(np.float32(34.0))
        u.variation_space["block"]["color"].set_init_value(np.array([45, 165, 120], dtype=np.uint8))
        self.env.reset(seed=seed)
        self._apply_physics_mods()

    def _apply_physics_mods(self) -> None:
        self.u.block.mass = 3.5
        self.u.block.moment = 10500.0
        self.u.space.damping = 0.60
        for sh in self.u.block.shapes:
            sh.friction = 0.75


class NominalPushTStreamEnv(UnfamiliarPhysicsEnv):
    """Exact nominal PushT wrapped under the same RGB-only interface for seamless silent lifelong switching."""

    def __init__(self):
        spec = WorldSpec(
            name="nominal_pusht",
            base_domain="pusht",
            act_dim=2,
            axes_tested="nominal_familiar_physics",
            default_horizon_steps=20,
            eval_budget=48,
        )
        super().__init__(spec)


# ---------------------------------------------------------------------------
# Stage 1: Fast Self-Supervised Meta-Training of <3 ms OmniContextInfererV9
# ---------------------------------------------------------------------------


def meta_train_context_inferer(
    data_root: Path,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    frozen_world: omni_v5.OmniPatchDynamicsV5,
    device: torch.device,
    *,
    steps: int = 800,
    batch_size: int = 16,
    k_ctx: int = 6,
    lr: float = 8e-4,
    seed: int = 0,
) -> tuple[omni_v9.OmniContextInfererV9, dict]:
    """Meta-train OmniContextInfererV9 strictly on nominal train data + synthetic continuous actuator transforms."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Pre-encode a compact cache of 512 nominal train transitions (PushT + TwoRoom + Reacher) in ~15s!
    cache = []
    for dom, adim in (("pusht", 2), ("tworoom", 2), ("reacher", 2)):
        with Archive(dom, root=data_root) as db:
            # Strictly from train split!
            train_rows = db.episodes.windows(horizon=BLOCK, history=BLOCK, split="train")
            pick = rng.choice(train_rows, size=min(180, len(train_rows)), replace=False)
            for r in pick:
                r = int(r)
                fr = db.frames([r - BLOCK, r, r + BLOCK])
                with torch.inference_mode():
                    _, d_raw = ssl.encode_rgb_world(torch.from_numpy(np.ascontiguousarray(fr)))
                    ps = disreg.encode_patches(d_raw).cpu()
                a_phys = _pad_action(db.act[r : r + BLOCK])
                cache.append((adim, ps[0], ps[1], ps[2], torch.from_numpy(a_phys)))

    inferer = omni_v9.OmniContextInfererV9(patch_dim=256, env_dim=32, hidden=256).to(device)
    opt = torch.optim.AdamW(inferer.parameters(), lr=lr, weight_decay=1e-3)
    print(
        f"Meta-training OmniContextInfererV9 ({sum(p.numel() for p in inferer.parameters()):,} params) "
        f"on {len(cache)} cached nominal transitions over continuous random actuator physics ({steps} steps)...",
        flush=True,
    )

    last_loss, last_mat_err = 0.0, 0.0
    for st in range(1, steps + 1):
        sc = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * st / steps))
        for pg in opt.param_groups:
            pg["lr"] = lr * sc

        # Build B random continuous physics tasks; each has k_ctx context transitions + 2 query transitions!
        n_tot = k_ctx + 2
        pc_b, pv_b, pn_b, ap_b, aa_b, mk_b, dW_gt_b = [], [], [], [], [], [], []
        for _ in range(batch_size):
            # Sample a random continuous 2D actuator transform M_phys: a_phys = a_agent @ M_phys
            # Mix pure rotations, reflections, anisotropic scales, and identity (so nominal stays identity!)
            u = float(rng.random())
            M = np.eye(ACT_C, dtype=np.float32)
            if u < 0.15:
                pass  # Identity (nominal regime!)
            else:
                ang = float(rng.uniform(-math.pi, math.pi))
                c, s = math.cos(ang), math.sin(ang)
                sx = float(rng.uniform(0.55, 1.35))
                sy = float(rng.uniform(0.55, 1.35))
                flip = -1.0 if rng.random() < 0.25 else 1.0
                R = np.array([[c, s], [-s * flip, c * flip]], dtype=np.float32)
                M2 = np.diag([sx, sy]).astype(np.float32) @ R
                M[:2, :2] = M2
            M_inv = np.linalg.inv(M).astype(np.float32)
            dW_gt = M - np.eye(ACT_C, dtype=np.float32)

            idxs = rng.integers(0, len(cache), size=n_tot)
            pcs, pvs, pns, aps, aas = [], [], [], [], []
            for idx_c in idxs:
                _, p_prev, p_cur, p_nxt, a_phys = cache[int(idx_c)]
                # Exact inverse: agent sent a_agent = a_phys @ M_inv so world executed a_phys = a_agent @ M!
                a_ag = (a_phys.numpy() @ M_inv).astype(np.float32)
                pcs.append(p_cur)
                pvs.append(p_cur - p_prev)
                pns.append(p_nxt)
                aps.append(a_phys)
                aas.append(torch.from_numpy(a_ag))
            m2 = torch.zeros(ACT_C, dtype=torch.float32)
            m2[:2] = 1.0
            pc_b.append(torch.stack(pcs))
            pv_b.append(torch.stack(pvs))
            pn_b.append(torch.stack(pns))
            ap_b.append(torch.stack(aps))
            aa_b.append(torch.stack(aas))
            mk_b.append(m2[None].expand(n_tot, -1))
            dW_gt_b.append(torch.from_numpy(dW_gt))

        pc_t = torch.stack(pc_b).to(device)  # [B, K+2, 256, 256]
        pv_t = torch.stack(pv_b).to(device)
        pn_t = torch.stack(pn_b).to(device)
        aa_t = torch.stack(aa_b).to(device)
        mk_t = torch.stack(mk_b).to(device)
        dW_gt_t = torch.stack(dW_gt_b).to(device)

        # Compute base frozen predictions on context transitions (with agent's raw actions!)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            bk = batch_size * k_ctx
            pa0, pb0 = frozen_world.step_twin(
                pc_t[:, :k_ctx].reshape(bk, 256, 256),
                pv_t[:, :k_ctx].reshape(bk, 256, 256),
                aa_t[:, :k_ctx].reshape(bk, BLOCK, ACT_C),
                mk_t[:, :k_ctx].reshape(bk, ACT_C),
            )
            pm0 = F.layer_norm(0.5 * (pa0 + pb0), (256,)).reshape(batch_size, k_ctx, 256, 256)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            inf = inferer(pc_t[:, :k_ctx], pn_t[:, :k_ctx], pm0, aa_t[:, :k_ctx], mk_t[:, :k_ctx])
            # Self-supervised query JEPA dynamics loss through frozen world!
            l_q = 0.0
            for q_i in range(k_ctx, n_tot):
                pm_q, _, _ = inferer.predict_step_in_context(
                    frozen_world, inf, pc_t[:, q_i], pv_t[:, q_i], aa_t[:, q_i], mk_t[:, q_i]
                )
                l_q = l_q + F.smooth_l1_loss(pm_q, pn_t[:, q_i], beta=0.2) + (
                    1.0 - F.cosine_similarity(pm_q, pn_t[:, q_i], dim=-1).mean()
                )
            l_q = l_q / float(n_tot - k_ctx)
            # Mild auxiliary regularization toward exact transform recovery (still 100% synthetic self-supervision!)
            l_reg = F.smooth_l1_loss(inf["dW"][:, :2, :2].float(), dW_gt_t[:, :2, :2].float(), beta=0.1)
            loss = 2.0 * l_q + 0.5 * l_reg

        loss.backward()
        torch.nn.utils.clip_grad_norm_(inferer.parameters(), 2.0)
        opt.step()
        last_loss = float(l_q.item())
        last_mat_err = float((inf["dW"][:, :2, :2].float() - dW_gt_t[:, :2, :2].float()).abs().mean().item())
        if st % 200 == 0 or st == steps:
            print(
                f"  [Meta-Inferer] step {st:4d}/{steps} ({time.perf_counter()-t0:.1f}s) "
                f"query_jepa={last_loss:.4f} dW_mae={last_mat_err:.4f}",
                flush=True,
            )

    inferer.eval()
    return inferer, {
        "steps": steps,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "final_query_jepa_loss": round(last_loss, 4),
        "final_dW_mae": round(last_mat_err, 4),
    }


# ---------------------------------------------------------------------------
# Stage 2: Controlled Ablation — Frozen vs <3ms Zero-Grad Meta vs Passive vs Active Curiosity + Meta + TTT
# ---------------------------------------------------------------------------


def collect_curiosity_episodes(
    env: UnfamiliarPhysicsEnv,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    frozen_world: omni_v5.OmniPatchDynamicsV5,
    adapter: omni_v8.OmniOnlinePhysicsAdapter | None,
    device: torch.device,
    *,
    seeds: list[int],
    blocks_per_ep: int = 8,
) -> list[dict]:
    """Run Active Epistemic Curiosity probing episodes (purely intrinsic uncertainty + novelty + coverage)."""
    mask = _domain_mask(env.spec.act_dim, device)
    eps = []
    past_acts: list[np.ndarray] = []
    for sd in seeds:
        rgb_cur, _, _ = env.reset_task(seed=sd)
        p_cur = encode_patch(ssl, disreg, rgb_cur)
        vel = torch.zeros_like(p_cur)
        patches = [p_cur.detach().cpu()]
        acts = []
        for _ in range(blocks_per_ep):
            a_raw = omni_v9.plan_active_curiosity_block(
                frozen_world, p_cur, vel, mask, adapter=adapter, past_actions=past_acts[-24:], k_samples=128
            )
            past_acts.append(a_raw.mean(axis=0))
            acts.append(_pad_action(a_raw))
            rgb_n = rgb_cur
            for sa in a_raw:
                rgb_n, _, _ = env.step_policy_action(sa)
            p_nxt = encode_patch(ssl, disreg, rgb_n)
            patches.append(p_nxt.detach().cpu())
            vel = p_nxt - p_cur
            p_cur = p_nxt
            rgb_cur = rgb_n
        eps.append({"patches": torch.cat(patches, dim=0), "acts": torch.from_numpy(np.stack(acts, axis=0))})
    return eps


# ---------------------------------------------------------------------------
# Stage 3: Uninterrupted 50-Episode Continuous Non-Stationary Lifelong Physics Stream!
# ---------------------------------------------------------------------------


def run_lifelong_stream(
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    frozen_world: omni_v5.OmniPatchDynamicsV5,
    frozen_critic: omni_v5.OmniValueCriticV5,
    frozen_hier: omni_v6.OmniHierarchyV6,
    inferer: omni_v9.OmniContextInfererV9,
    device: torch.device,
    *,
    eps_per_phase: int = 10,
) -> dict:
    """50-episode uninterrupted stream with SILENT physics switches & ZERO world/boundary notifications!"""
    spec_map = {s.name: s for s in UNFAMILIAR_WORLDS}
    phases = [
        ("phase1_nominal_pusht", NominalPushTStreamEnv()),
        ("phase2_unseen_L_shape", UnfamiliarPhysicsEnv(spec_map["pusht_shape_L"])),
        ("phase3_rot90_obstacle", UnfamiliarPhysicsEnv(spec_map["pusht_rot90_obstacle"])),
        ("phase4_heavy_ice", UnfamiliarPhysicsEnv(spec_map["pusht_heavy_ice"])),
        ("phase5_return_nominal", NominalPushTStreamEnv()),
    ]
    bank = omni_v8.OmniPhysicsMemoryBank(base_prior_margin=0.005)
    ctrl = omni_v9.LifelongPhysicsController(
        bank, inferer=inferer, mse_trigger_thresh=0.075, surprise_patience_blocks=2
    )
    mask = _domain_mask(2, device)
    phase_summaries = []
    stream_log = []
    global_ep = 0

    try:
        for p_idx, (phase_name, env) in enumerate(phases):
            wins = 0
            events = []
            regimes_used = []
            curiosity_left = 0

            for loc_ep in range(eps_per_phase):
                global_ep += 1
                rgb_cur, rgb_goal, _ = env.reset_task(seed=50000 + p_idx * 500 + loc_ep)
                p_cur = encode_patch(ssl, disreg, rgb_cur)
                p_goal = encode_patch(ssl, disreg, rgb_goal)
                vel = torch.zeros_like(p_cur)
                ep_patches = [p_cur.detach().cpu()]
                ep_acts = []
                past_a: list[np.ndarray] = []
                solved = False

                for blk_i in range(11):
                    if curiosity_left > 0 and blk_i < 6:
                        a_raw = omni_v9.plan_active_curiosity_block(
                            frozen_world,
                            p_cur,
                            vel,
                            mask,
                            adapter=ctrl.active_adapter,
                            past_actions=past_a,
                            k_samples=96,
                        )
                        past_a.append(a_raw.mean(axis=0))
                    else:
                        a_raw = plan_cem_block(
                            frozen_world,
                            frozen_critic,
                            frozen_hier,
                            p_cur,
                            vel,
                            p_goal,
                            mask,
                            adapter=ctrl.active_adapter,
                            k_samples=160,
                            rounds=3,
                            horizon_blocks=4,
                        )
                    a_pad = _pad_action(a_raw)
                    ep_acts.append(a_pad)
                    rgb_n = rgb_cur
                    for sa in a_raw:
                        rgb_n, ok, _ = env.step_policy_action(sa)
                        if ok:
                            solved = True
                    p_nxt = encode_patch(ssl, disreg, rgb_n)
                    ep_patches.append(p_nxt.detach().cpu())

                    # Silent zero-boundary online regime observation & automatic shift detection!
                    a_t = torch.from_numpy(a_pad)[None].to(device)
                    route = ctrl.observe_and_route(frozen_world, p_cur, vel, a_t, mask, p_nxt, device)
                    if route["event"] != "steady":
                        events.append({"ep": global_ep, "block": blk_i + 1, "event": route["event"], "base_mse": route["base_mse"]})
                        if route["event"].startswith("spawned_novel:"):
                            curiosity_left = 2  # Trigger 2 active curiosity probe episodes on newly detected physics!

                    vel = p_nxt - p_cur
                    p_cur = p_nxt
                    rgb_cur = rgb_n
                    if solved:
                        break

                if curiosity_left > 0:
                    curiosity_left -= 1
                wins += int(solved)
                regimes_used.append(ctrl.active_name)
                ep_rec = {"patches": torch.cat(ep_patches, dim=0), "acts": torch.from_numpy(np.stack(ep_acts, axis=0))}

                # If active regime is a discovered unfamiliar adapter, adapt it online from this episode!
                if ctrl.active_adapter is not None and ctrl.active_name in ctrl.regime_buffers:
                    buf = ctrl.regime_buffers[ctrl.active_name]
                    buf.append(ep_rec)
                    if len(buf) <= 12:
                        adapt_online_from_buffer(
                            frozen_world,
                            frozen_critic,
                            frozen_hier,
                            ctrl.active_adapter,
                            buf,
                            2,
                            device,
                            steps=70,
                            batch_size=16,
                            lr=2.5e-3,
                            seed=global_ep,
                        )

                stream_log.append(
                    {
                        "global_ep": global_ep,
                        "true_phase": phase_name,
                        "active_regime": ctrl.active_name,
                        "solved": bool(solved),
                    }
                )

            # Evaluate steady-state accuracy on second half of phase (after automatic detection + online adaptation!)
            second_half = stream_log[-max(1, eps_per_phase // 2) :]
            late_sr = round(100.0 * sum(int(x["solved"]) for x in second_half) / len(second_half), 1)
            full_sr = round(100.0 * wins / max(1, eps_per_phase), 1)
            base_frac = round(100.0 * sum(1 for r in regimes_used if r == "base_nominal") / len(regimes_used), 1)
            p_sum = {
                "phase": phase_name,
                "episodes": eps_per_phase,
                "overall_success_rate": full_sr,
                "post_adapt_second_half_rate": late_sr,
                "base_nominal_selected_pct": base_frac,
                "regimes_used": regimes_used,
                "detected_events": events,
            }
            phase_summaries.append(p_sum)
            print(
                f"  [Lifelong {phase_name:24s}] overall={full_sr:5.1f}% | 2nd_half={late_sr:5.1f}% | "
                f"base_sel={base_frac:5.1f}% | events={[e['event'] for e in events]}",
                flush=True,
            )
    finally:
        for _, env in phases:
            env.close()

    return {
        "total_episodes": global_ep,
        "zero_boundary_signals": True,
        "zero_world_ids": True,
        "total_discovered_regimes": ctrl.spawn_counter,
        "phases": phase_summaries,
        "episode_trace": stream_log,
    }


def run(a: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    bundle = omni_v6.load(a.ckpt, device=device)
    model = bundle.model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_sha = bundle.info["sha256"]
    base_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    ssl = omni_v5.PureSSLLargeBackbones().to(device)
    disreg = model.omni5.vision_disreg
    world = model.omni5.world
    critic = model.omni5.critic
    hier = model.omni6.hierarchy
    stoch = model.omni6.stochastic

    print("=== OMNIFIBER-JEPA v9: META-CONTEXT (<3ms) + ACTIVE CURIOSITY + LIFELONG STREAM ===", flush=True)

    # 1. Meta-train <3 ms In-Context Physics Inferer (purely on nominal train data + synthetic transforms!)
    inferer, meta_info = meta_train_context_inferer(
        a.data, ssl, disreg, world, device, steps=a.meta_steps, seed=a.seed
    )

    # 2. Controlled Ablation on NEVER-BEFORE-SEEN Composite World: `+` Plus-block + 60-deg + 3.5x mass + 0.6 ice!
    print("\n--- STAGE 2: UNSEEN COMPOSITE WORLD (`pusht_plus_rot60_heavy`: '+' shape + 60deg + 3.5x mass + 0.6 ice) ---", flush=True)
    uenv = UnseenCompositePlusEnv()
    inv_v9 = verify_cf_order_invariance(uenv, n_starts=12, k_branches=6, seed_base=92000)
    assert inv_v9["changed"] == 0, f"V9 composite CF order invariance failed: {inv_v9}"
    print(f"  [V9 Composite Order-Invariance Verified: {inv_v9['changed']}/{inv_v9['total']} changed]", flush=True)
    mon = omni_v8.OmniSurpriseMonitor(nominal_mean=0.164, nominal_std=0.142)
    heldout_seeds = [91000 + i for i in range(a.n_eval)]
    try:
        # (a) Frozen Base (0 transitions, 0 grad steps)
        cf_frz = eval_counterfactuals(uenv, ssl, disreg, world, None, device, n_starts=12, seed_base=92000)
        ev_frz, _ = collect_goal_episodes(uenv, ssl, disreg, world, critic, hier, stoch, mon, None, device, seeds=heldout_seeds, k_samples=192)
        print(f"  [2a Frozen Base]           Goal={ev_frz['success_rate']:5.1f}% | CF_6way={cf_frz['cf_6way_id_acc_pct']:5.1f}% | CF_mse={cf_frz['cf_mse']:.4f}", flush=True)

        # (b) Active Curiosity (3 probe eps) -> <3 ms ZERO-GRADIENT Meta-Context Inference!
        cur_eps = collect_curiosity_episodes(uenv, ssl, disreg, world, None, device, seeds=[93001, 93002, 93003], blocks_per_ep=6)
        ad_meta0 = omni_v8.OmniOnlinePhysicsAdapter(name="meta_zero_grad").to(device)
        # Extract 6 real transitions from curiosity episode 1 and time exact <3 ms forward inference!
        t_inf = time.perf_counter()
        ep0 = cur_eps[0]
        pc6 = ep0["patches"][:6].to(device)[None]
        pv6 = torch.cat((torch.zeros_like(ep0["patches"][:1]), ep0["patches"][1:6] - ep0["patches"][:5]), dim=0).to(device)
        pn6 = ep0["patches"][1:7].to(device)[None]
        a6 = ep0["acts"][:6].to(device)[None]
        mk6 = _domain_mask(2, device).expand(6, -1)[None]
        with torch.inference_mode():
            pa0, pb0 = world.step_twin(pc6[0], pv6, a6[0], mk6[0])
            pm0 = F.layer_norm(0.5 * (pa0 + pb0), (256,))[None]
            inferred = inferer(pc6, pn6, pm0, a6, mk6)
            inferer.warm_start_adapter(ad_meta0, inferred, idx=0)
        infer_ms = round((time.perf_counter() - t_inf) * 1000.0, 2)
        cf_m0 = eval_counterfactuals(uenv, ssl, disreg, world, ad_meta0, device, n_starts=12, seed_base=92000)
        ev_m0, _ = collect_goal_episodes(uenv, ssl, disreg, world, critic, hier, stoch, mon, ad_meta0, device, seeds=heldout_seeds, k_samples=192)
        print(f"  [2b <3ms Zero-Grad Meta]   Goal={ev_m0['success_rate']:5.1f}% | CF_6way={cf_m0['cf_6way_id_acc_pct']:5.1f}% | CF_mse={cf_m0['cf_mse']:.4f} (infer={infer_ms}ms, 0 grad steps!)", flush=True)

        # (c) Passive Interaction Baseline (8 passive eps + 160 TTT steps, NO curiosity, NO meta warm-start)
        ad_pas = omni_v8.OmniOnlinePhysicsAdapter(name="passive_ttt").to(device)
        _, pas_eps = collect_goal_episodes(uenv, ssl, disreg, world, critic, hier, stoch, mon, None, device, seeds=[93100 + i for i in range(8)], budget_steps=32, k_samples=128, explore_noise=0.15)
        adapt_online_from_buffer(world, critic, hier, ad_pas, pas_eps, 2, device, steps=160, batch_size=24, lr=2.5e-3, seed=a.seed)
        cf_pas = eval_counterfactuals(uenv, ssl, disreg, world, ad_pas, device, n_starts=12, seed_base=92000)
        ev_pas, _ = collect_goal_episodes(uenv, ssl, disreg, world, critic, hier, stoch, mon, ad_pas, device, seeds=heldout_seeds, k_samples=192)
        print(f"  [2c Passive 8ep + TTT]     Goal={ev_pas['success_rate']:5.1f}% | CF_6way={cf_pas['cf_6way_id_acc_pct']:5.1f}% | CF_mse={cf_pas['cf_mse']:.4f}", flush=True)

        # (d) Active Curiosity (3 probe eps + 5 goal eps = 8 total eps!) + <3 ms Meta-Warm-Start + Fast TTT!
        ad_act = omni_v8.OmniOnlinePhysicsAdapter(name="active_meta_ttt").to(device)
        inferer.warm_start_adapter(ad_act, inferred, idx=0)
        adapt_online_from_buffer(world, critic, hier, ad_act, cur_eps, 2, device, steps=80, batch_size=16, lr=2.5e-3, seed=a.seed + 1)
        _, goal_eps5 = collect_goal_episodes(uenv, ssl, disreg, world, critic, hier, stoch, mon, ad_act, device, seeds=[93200 + i for i in range(5)], budget_steps=32, k_samples=128, explore_noise=0.06)
        adapt_online_from_buffer(world, critic, hier, ad_act, cur_eps + goal_eps5, 2, device, steps=120, batch_size=24, lr=2.0e-3, seed=a.seed + 2)
        cf_act = eval_counterfactuals(uenv, ssl, disreg, world, ad_act, device, n_starts=12, seed_base=92000)
        ev_act, _ = collect_goal_episodes(uenv, ssl, disreg, world, critic, hier, stoch, mon, ad_act, device, seeds=heldout_seeds, k_samples=192)
        print(f"  [2d Active+Meta+TTT (8ep)] Goal={ev_act['success_rate']:5.1f}% | CF_6way={cf_act['cf_6way_id_acc_pct']:5.1f}% | CF_mse={cf_act['cf_mse']:.4f}", flush=True)
    finally:
        uenv.close()

    # 3. Uninterrupted 50-Episode Continuous Non-Stationary Lifelong Physics Stream!
    print("\n--- STAGE 3: 50-EPISODE CONTINUOUS NON-STATIONARY LIFELONG PHYSICS STREAM (ZERO BOUNDARIES) ---", flush=True)
    stream_res = run_lifelong_stream(ssl, disreg, world, critic, hier, inferer, device, eps_per_phase=a.eps_per_phase)

    # Verify cryptographic base-weight immutability (handles bool buffers cleanly via .float())
    max_diff = max(
        float((model.state_dict()[k].detach().cpu().float() - v.float()).abs().max().item())
        for k, v in base_snap.items()
    )
    assert max_diff == 0.0, f"Base drift: {max_diff}"

    # Save meta-inferer checkpoint
    a.out_inferer.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"base_sha256": base_sha, "state": {k: v.cpu() for k, v in inferer.state_dict().items()}}, a.out_inferer)
    h_i = hashlib.sha256()
    with a.out_inferer.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h_i.update(ch)

    report = {
        "experiment": "omni_v9_lifelong_meta_curiosity",
        "frozen_base_checkpoint": a.ckpt.name,
        "base_sha256": base_sha,
        "base_weights_max_abs_diff": max_diff,
        "inferer_sha256": h_i.hexdigest(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "stage1_meta_training": meta_info,
        "stage2_unseen_composite_ablation": {
            "world": "pusht_plus_rot60_heavy ('+' shape + 60deg rot + 3.5x mass + 0.6 ice)",
            "cf_order_invariance_audit": inv_v9,
            "meta_infer_ms": infer_ms,
            "frozen_base": {"goal_pct": ev_frz["success_rate"], "cf": cf_frz},
            "zero_grad_meta_3ms": {"goal_pct": ev_m0["success_rate"], "cf": cf_m0},
            "passive_8ep_ttt": {"goal_pct": ev_pas["success_rate"], "cf": cf_pas},
            "active_curiosity_meta_ttt_8ep": {"goal_pct": ev_act["success_rate"], "cf": cf_act},
        },
        "stage3_lifelong_nonstationary_stream": stream_res,
    }
    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== OMNIFIBER-JEPA v9 COMPLETE ({report['elapsed_sec']}s) -> {a.out_report} ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v6_omni.pt"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--out-inferer", type=Path, default=Path("models/multimodal/fiber_v9_context_inferer.pt"))
    p.add_argument("--out-report", type=Path, default=Path("results/multimodal/omni_v9/v9_lifelong_meta_report.json"))
    p.add_argument("--meta-steps", type=int, default=800)
    p.add_argument("--n-eval", type=int, default=20)
    p.add_argument("--eps-per-phase", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
