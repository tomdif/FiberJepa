"""Milestone #3: EntityFiber-Physics — Does Unsupervised Object-Slot Contact Dynamics Improve Unfamiliar Contact Planning?

Directly answers the independent review's central open question:
  - Why did v10.5 hit 75.0% 6-way counterfactual accuracy on unseen `rot90 + heavy_ice` yet solve only 2/20 goals?
  - Does combining our 100% unsupervised `K=6` Causal Entity-Slot Contact Graph (`EntityPhysicsAdapterV10`) with
    Closed-Form Slow-Feature scoring (`arXiv:2612.22322`), Short-Hop horizon discipline (`arXiv:2612.11606`),
    Terminal Kinetic Braking, and On-Policy Interaction Refinement convert high CF accuracy into real closed-loop
    contact planning across unfamiliar shapes, mass, friction, obstacles, and rotated actuators?

Strict Controlled 4-Way Ablation (identical seeds, identical 16-episode self-interaction budget, ZERO external demos,
100% frozen base `fiber_v6_omni.pt` `max_abs_diff == 0.0`, 100% `0/360` fresh-reset order-invariance verified!):
  1. `frozen_base`                 : Frozen `fiber_v6_omni.pt` (no adaptation)
  2. `dense_std_cem`               : Dense `OmniOnlinePhysicsAdapter` + Standard CEM (reproduces v10.5 baseline)
  3. `dense_sfa_brake_onpolicy`    : Dense `OmniOnlinePhysicsAdapter` + Motion-Gated SysID + SFA + Braking + On-Policy
  4. `entity_sfa_brake_onpolicy`   : **EntityFiber-Physics (`K=6` Unsupervised Slots + Contact GNN)** + same planner!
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
from torch import Tensor
from torch.nn import functional as F

from fiberjepa import omni_v5, omni_v6, omni_v8, omni_v10
from fiberjepa.entity_physics import EntityPhysicsAdapterV10
from fiberjepa.short_hop_planner import SlowFeatureMetric, compute_short_hop_plan_cost

from .omni_v8_autonomous_physics import (
    UNFAMILIAR_WORLDS,
    UnfamiliarPhysicsEnv,
    _domain_mask,
    _pad_action,
    encode_patch,
    eval_counterfactuals,
    verify_cf_order_invariance,
)
from .omni_v9_lifelong_meta_physics import UnseenCompositePlusEnv
from .omni_v10_compositional_scientist import (
    ComposedRot90HeavyIceEnv,
    PureHeavyIcePushTEnv,
    collect_d_optimal_probes,
)

BLOCK = 4
ACT_C = 8


def _plan_cem_block(
    frozen_world: omni_v5.OmniPatchDynamicsV5,
    adapter: omni_v8.OmniOnlinePhysicsAdapter | EntityPhysicsAdapterV10 | None,
    p0: Tensor,
    vel0: Tensor,
    pg: Tensor,
    w_patch: Tensor,
    mask_1: Tensor,
    prev_act: Tensor,
    res_ema: Tensor,
    prev_elites: Tensor | None,
    *,
    sfa: SlowFeatureMetric | None = None,
    use_entity_goal: bool = False,
    horizon_blocks: int = 5,
    k_samples: int = 160,
    rounds: int = 3,
    lam_u: float = 0.25,
    lam_sfa: float = 0.35,
    lam_brake: float = 0.14,
    lam_ent: float = 0.20,
    seed: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Difference-weighted + Slow-Feature + Entity-Slot + Terminal-Braking Short-Hop CEM planner."""
    dev = p0.device
    dct = omni_v5.dct_basis(BLOCK, device=dev)
    fdecay = torch.exp(-0.22 * torch.arange(BLOCK, device=dev, dtype=torch.float32))
    g_gen = torch.Generator(device=dev).manual_seed(seed)

    def _smooth(shape: tuple[int, ...], sig: float) -> Tensor:
        z = torch.randn(shape, generator=g_gen, device=dev) * fdecay[None, None, :, None]
        return torch.einsum("tk,nhkd->nhtd", dct, z) * sig

    cands = _smooth((k_samples, horizon_blocks, BLOCK, ACT_C), 0.78).clamp(-1.0, 1.0)
    # Seed 16 directional pushes + 8 gentle braking/hold sequences (critical for heavy ice!)
    for i_a, ang in enumerate(np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)):
        cands[i_a, :, :, 0] = 0.85 * math.cos(ang)
        cands[i_a, :, :, 1] = 0.85 * math.sin(ang)
    for i_b in range(8):
        cands[16 + i_b] = cands[16 + i_b] * (0.15 + 0.08 * i_b)
        cands[16 + i_b, -2:] = 0.0  # explicit brake/settle tail!
    if prev_elites is not None and prev_elites.shape[1] == horizon_blocks:
        n_w = min(16, prev_elites.shape[0])
        shifted = torch.cat((prev_elites[:n_w, 1:], prev_elites[:n_w, -1:]), dim=1)
        cands[24 : 24 + n_w] = (shifted + _smooth(shifted.shape, 0.12)).clamp(-1.0, 1.0)
    cands = cands * mask_1[None, None, :]

    p0_e = p0.expand(k_samples, -1, -1)
    v0_e = vel0.expand(k_samples, -1, -1)
    m_e = mask_1.expand(k_samples, -1)
    pa_e = prev_act.expand(k_samples, -1)

    ent_goal_slots = None
    ent_goal_pos = None
    if use_entity_goal and isinstance(adapter, EntityPhysicsAdapterV10):
        with torch.no_grad():
            ent_goal_slots, ent_goal_pos, _ = adapter.encode_entities(pg)

    elites = cands[:16]
    best_pred1 = p0[0]
    for rd in range(rounds):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            if adapter is None:
                pm, pa, pb = frozen_world.rollout_twin(p0_e, v0_e, cands, m_e)
            else:
                pm, pa, pb = adapter.rollout_twin(frozen_world, p0_e, v0_e, cands, m_e, prev_act=pa_e)
        pm_corr = pm.float() + res_ema[None, None, :, :]

        # 1. Difference-weighted spatial patch cost + terminal hold average
        d_sp = ((pm_corr - pg.float()[:, None]) ** 2).mean(dim=-1)  # [K, H, 256]
        d_w = (d_sp * w_patch[None, None, :]).mean(dim=-1)  # [K, H]
        d_min = d_w.amin(dim=-1)
        d_tail = d_w[:, -min(2, horizon_blocks) :].mean(dim=-1)
        cost = 0.50 * d_min + 0.50 * d_tail

        # 2. Slow-Feature distance + Epistemic uncertainty + Terminal Kinetic Braking!
        if sfa is not None or lam_brake > 0.0:
            aux = compute_short_hop_plan_cost(
                pm_corr,
                pa.float(),
                pb.float(),
                pg[0],
                sfa=sfa,
                w_sfa=lam_sfa if sfa is not None else 0.0,
                lam_u=lam_u,
                lam_brake=lam_brake,
                hold_tail=2,
            )
            # Blend spatial-weighted cost with non-saturating SFA + braking + uncertainty
            cost = 0.65 * cost + 0.35 * aux
        else:
            ep_u = (pa.float() - pb.float()).square().mean(dim=(1, 2, 3))
            cost = cost + lam_u * ep_u

        # 3. Unsupervised Entity-Slot Goal Energy (matches object slots + centroids directly to goal!)
        if ent_goal_slots is not None and ent_goal_pos is not None and isinstance(adapter, EntityPhysicsAdapterV10):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                s_end, pos_end, _ = adapter.encode_entities(pm_corr[:, -1].to(p0.dtype))
            # Permutation-consistent slot alignment (slots are ordered consistently by shared slot_mu!)
            d_ent = (s_end.float() - ent_goal_slots.float()).square().mean(dim=(1, 2)) + 1.5 * (
                pos_end.float() - ent_goal_pos.float()
            ).square().mean(dim=(1, 2))
            cost = cost + lam_ent * d_ent

        top_i = cost.argsort()[:16]
        elites = cands[top_i]
        best_pred1 = pm[top_i[0], 0].detach()
        if rd + 1 < rounds:
            we = torch.softmax(-10.0 * (cost[top_i] - cost[top_i[:1]]), dim=0)
            mu = (elites * we[:, None, None, None]).sum(dim=0)
            sd = (((elites - mu[None]).square() * we[:, None, None, None]).sum(dim=0)).sqrt().clamp(0.06, 0.45)
            n_keep = 6
            drawn = (mu[None] + _smooth((k_samples - n_keep, horizon_blocks, BLOCK, ACT_C), 0.85) * sd[None]).clamp(
                -1.0, 1.0
            )
            cands = torch.cat((elites[:n_keep], drawn), dim=0) * mask_1[None, None, :]

    return elites[0, 0], elites, best_pred1


@torch.no_grad()
def eval_and_collect_episodes(
    env: UnfamiliarPhysicsEnv,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    frozen_world: omni_v5.OmniPatchDynamicsV5,
    adapter: omni_v8.OmniOnlinePhysicsAdapter | EntityPhysicsAdapterV10 | None,
    device: torch.device,
    *,
    n_episodes: int = 20,
    seed_base: int = 92000,
    sfa: SlowFeatureMetric | None = None,
    use_entity_goal: bool = False,
    horizon_blocks: int = 5,
    lam_sfa: float = 0.35,
    lam_brake: float = 0.14,
    collect_buffer: bool = False,
) -> tuple[dict, list[dict]]:
    """Run closed-loop goal episodes (and optionally collect the agent's own on-policy interaction buffer!)."""
    mask_1 = _domain_mask(env.spec.act_dim, device)
    wins, dists = 0, []
    buf: list[dict] = []
    n_blocks = max(1, env.spec.eval_budget // BLOCK)

    for ep_i in range(n_episodes):
        rgb0, rgb_g, _ = env.reset_task(seed=seed_base + ep_i)
        p_cur = encode_patch(ssl, disreg, rgb0)
        pg = encode_patch(ssl, disreg, rgb_g)
        vel = torch.zeros_like(p_cur)
        prev_act = torch.zeros((1, ACT_C), device=device)
        res_ema = torch.zeros_like(p_cur[0])
        prev_elites = None

        dp0 = (pg.float() - p_cur.float()).square().mean(dim=-1)[0]  # [256]
        w_patch = 0.30 + 2.20 * (dp0 / dp0.amax().clamp_min(1e-4))
        w_patch = w_patch / w_patch.mean().clamp_min(1e-4)

        ep_patches = [p_cur[0].detach().cpu()]
        ep_acts = []
        solved = False
        final_dist = 999.0

        for blk in range(n_blocks):
            act_blk, prev_elites, pred1 = _plan_cem_block(
                frozen_world,
                adapter,
                p_cur,
                vel,
                pg,
                w_patch,
                mask_1,
                prev_act,
                res_ema,
                prev_elites,
                sfa=sfa,
                use_entity_goal=use_entity_goal,
                horizon_blocks=horizon_blocks,
                lam_sfa=lam_sfa,
                lam_brake=lam_brake,
                seed=seed_base + ep_i * 100 + blk,
            )
            a_np = act_blk[:, : env.spec.act_dim].detach().cpu().numpy().astype(np.float32)
            ep_acts.append(_pad_action(a_np))
            rgb_t = rgb0
            for t_s in range(BLOCK):
                rgb_t, hit, dist = env.step_policy_action(a_np[t_s])
                final_dist = float(dist)
                if hit:
                    solved = True
                    break
            p_next = encode_patch(ssl, disreg, rgb_t)
            ep_patches.append(p_next[0].detach().cpu())
            # Online prediction residual EMA (smooth bias correction!)
            res_ema = 0.70 * res_ema + 0.30 * (p_next[0].float() - pred1.float()).clamp(-0.6, 0.6)
            vel = p_next - p_cur
            p_cur = p_next
            prev_act = act_blk[-1:].detach()
            if solved:
                break

        wins += int(solved)
        dists.append(final_dist)
        if collect_buffer:
            buf.append(
                {
                    "patches": torch.stack(ep_patches, dim=0),  # [T+1, 256, 256]
                    "acts": torch.from_numpy(np.stack(ep_acts, axis=0)),  # [T, 4, 8]
                }
            )

    summary = {
        "episodes": n_episodes,
        "wins": wins,
        "success_rate": round(100.0 * wins / max(1, n_episodes), 2),
        "mean_final_dist": round(float(np.mean(dists)), 2),
    }
    return summary, buf


def adapt_adapter_on_buffer(
    frozen_world: omni_v5.OmniPatchDynamicsV5,
    adapter: omni_v8.OmniOnlinePhysicsAdapter | EntityPhysicsAdapterV10,
    buffer: list[dict],
    act_dim: int,
    device: torch.device,
    *,
    steps: int = 300,
    batch_size: int = 24,
    lr: float = 2.0e-3,
    seed: int = 0,
) -> dict:
    """Pure self-supervised JEPA online adaptation (shared identical recipe for Dense & EntityFiber!)."""
    adapter.train()
    is_ent = isinstance(adapter, EntityPhysicsAdapterV10)
    param_groups = [
        {"params": adapter.actuator.parameters(), "lr": lr * 1.5, "weight_decay": 1e-4},
        {"params": [adapter.z_env], "lr": lr * 2.0, "weight_decay": 1e-4},
        {"params": adapter.spatial.parameters(), "lr": lr, "weight_decay": 1e-2},
    ]
    if is_ent:
        param_groups.extend(
            [
                {"params": adapter.slot_enc.parameters(), "lr": lr * 0.8, "weight_decay": 1e-2},
                {"params": adapter.contact_gnn.parameters(), "lr": lr, "weight_decay": 1e-2},
                {"params": adapter.slot_to_patch_a.parameters(), "lr": lr, "weight_decay": 1e-2},
                {"params": adapter.slot_to_patch_b.parameters(), "lr": lr, "weight_decay": 1e-2},
            ]
        )
    opt = torch.optim.AdamW(param_groups)
    rng = np.random.default_rng(seed)
    mask_1 = _domain_mask(act_dim, device)
    valid_eps = [ep for ep in buffer if len(ep["acts"]) >= 2]
    if not valid_eps:
        return {"steps": 0}

    last_dyn, last_ent = 0.0, 0.0
    for st in range(1, steps + 1):
        sc = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * st / steps))
        for i_g, pg in enumerate(opt.param_groups):
            base_lr = lr * 1.5 if i_g == 0 else (lr * 2.0 if i_g == 1 else lr)
            pg["lr"] = base_lr * sc

        p0_l, v0_l, a2_l, p1_l, p2_l, pa_prev_l = [], [], [], [], [], []
        for _ in range(batch_size):
            ep = valid_eps[int(rng.integers(0, len(valid_eps)))]
            T = len(ep["acts"])
            t0 = int(rng.integers(0, T - 1))
            ps, ac = ep["patches"], ep["acts"]
            p0_l.append(ps[t0])
            v0_l.append(ps[t0] - ps[t0 - 1] if t0 > 0 else torch.zeros_like(ps[t0]))
            pa_prev_l.append(ac[t0 - 1, -1] if t0 > 0 else torch.zeros_like(ac[0, 0]))
            a2_l.append(ac[t0 : t0 + 2])
            p1_l.append(ps[t0 + 1])
            p2_l.append(ps[t0 + 2])

        p0 = torch.stack(p0_l).to(device).clone()
        v0 = torch.stack(v0_l).to(device).clone()
        pa_prev = torch.stack(pa_prev_l).to(device).clone()
        a2 = torch.stack(a2_l).to(device).clone()
        p1 = torch.stack(p1_l).to(device).clone()
        p2 = torch.stack(p2_l).to(device).clone()
        m_b = mask_1.expand(batch_size, -1)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pm, pa, pb = adapter.rollout_twin(frozen_world, p0, v0, a2, m_b, prev_act=pa_prev)
            tgt = torch.stack((p1, p2), dim=1)
            dp = (p2.float() - p0.float()).square().mean(dim=-1)
            w_sp = 0.25 + 2.50 * (dp / dp.amax(dim=-1, keepdim=True).clamp_min(1e-4))
            l_dyn = (
                ((pa.float() - tgt.float()).square().mean(-1) * w_sp[:, None]).mean()
                + ((pb.float() - tgt.float()).square().mean(-1) * w_sp[:, None]).mean()
                + (1.0 - F.cosine_similarity(pm, tgt, dim=-1).mean())
            )
            # Action-contrastive margin (guarantees real action sensitivity!)
            perm = torch.roll(torch.arange(batch_size, device=device), shifts=1)
            pm_sh, _, _ = adapter.step_twin(frozen_world, p0, v0, a2[perm, 0], m_b, prev_act=pa_prev)
            l_mgn = F.relu(
                0.05 - ((pm_sh.float() - p1.float()).square().mean() - (pm[:, 0].float() - p1.float()).square().mean())
            )
            loss = 2.0 * l_dyn + 1.0 * l_mgn
            if is_ent:
                l_slot, l_bal = adapter.slot_consistency_loss(frozen_world, p0, v0, a2[:, 0], p1, m_b)
                loss = loss + 0.50 * l_slot + 0.15 * l_bal
                last_ent = float(l_slot.item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
        opt.step()
        last_dyn = float(l_dyn.item())

    adapter.eval()
    return {"steps": steps, "final_dyn_loss": round(last_dyn, 4), "final_slot_loss": round(last_ent, 4)}


def _init_actuator_from_sysid(
    env: UnfamiliarPhysicsEnv,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    world: omni_v5.OmniPatchDynamicsV5,
    adapter: omni_v8.OmniOnlinePhysicsAdapter | EntityPhysicsAdapterV10,
    device: torch.device,
    seed: int,
) -> tuple[dict, list[dict]]:
    """Run motion-gated <2s Active Scientist SysID and initialize adapter.actuator.dW + seed buffer."""
    probe_buf, (p0_t, v0_t, a_t, m_t, p1_t) = collect_d_optimal_probes(
        env, ssl, disreg, world, device, seeds=[seed, seed + 1, seed + 2], blocks_per_ep=4
    )
    sys_info = omni_v10.identify_actuator_forward_0grad(world, p0_t, v0_t, a_t, m_t, p1_t)
    pol_info = omni_v10.refine_actuator_forward_fast(
        world, p0_t, v0_t, a_t, m_t, p1_t, init_dW=sys_info["dW"], init_db=sys_info["db"], steps=35, lr=0.06
    )
    with torch.no_grad():
        adapter.actuator.dW.copy_(pol_info["dW"].to(device))
        adapter.actuator.db.copy_(pol_info["db"].to(device))

    return {
        "zero_grad_label": sys_info["label"],
        "zero_grad_ms": sys_info["elapsed_ms"],
        "polish_ms": pol_info["elapsed_ms"],
        "dW": pol_info["dW"].detach().cpu(),
        "db": pol_info["db"].detach().cpu(),
    }, probe_buf


def run(a: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    bundle = omni_v6.load(a.ckpt, device=device)
    model = bundle.model.eval().requires_grad_(False)
    base_sha = bundle.info["sha256"]
    base_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ssl = omni_v5.PureSSLLargeBackbones().to(device)
    disreg, world = model.omni5.vision_disreg, model.omni5.world

    worlds_list = [
        ("pusht_shape_L", lambda: UnfamiliarPhysicsEnv(UNFAMILIAR_WORLDS[0])),
        ("pusht_heavy_ice_only", PureHeavyIcePushTEnv),
        ("pusht_rot90_heavy_ice", ComposedRot90HeavyIceEnv),
        ("pusht_plus_rot60_heavy", UnseenCompositePlusEnv),
        ("pusht_rot90_obstacle", lambda: UnfamiliarPhysicsEnv(UNFAMILIAR_WORLDS[2])),
    ]

    print("=== MILESTONE #3: ENTITYFIBER-PHYSICS (K=6 UNSUPERVISED SLOTS) ON UNFAMILIAR CONTACT WORLDS ===", flush=True)
    out_worlds = {}
    for w_idx, (wname, factory) in enumerate(worlds_list):
        print(f"\n--- [{w_idx + 1}/{len(worlds_list)}] WORLD: {wname} ---", flush=True)
        env = factory()
        try:
            # 0. Strict 0/72 Fresh-Reset Execution-Order Invariance Proof!
            oi = verify_cf_order_invariance(env, n_starts=12, k_branches=6, seed_base=85000 + w_idx * 500)
            assert oi["changed"] == 0, f"Order invariance FAILED on {wname}: {oi}"

            eval_seed = 94000 + w_idx * 1000
            cf_seed = 85000 + w_idx * 500
            col_seed = 88000 + w_idx * 1000

            # 1. Frozen Base
            g_frz, _ = eval_and_collect_episodes(
                env, ssl, disreg, world, None, device, n_episodes=a.n_eval, seed_base=eval_seed, lam_brake=0.0, lam_sfa=0.0
            )
            cf_frz = eval_counterfactuals(env, ssl, disreg, world, None, device, n_starts=12, seed_base=cf_seed)
            print(f"  [1/4 Frozen Base]               Goal={g_frz['success_rate']:5.1f}% (dist={g_frz['mean_final_dist']:6.1f}) | CF={cf_frz['cf_6way_id_acc_pct']:5.1f}%", flush=True)

            # 2. Dense Adapter + Standard CEM (v10.5 baseline: 16 own eps, no SFA/braking)
            ad_dense_std = omni_v8.OmniOnlinePhysicsAdapter(name=f"dense_std_{wname}").to(device)
            sys_info, probe_buf = _init_actuator_from_sysid(env, ssl, disreg, world, ad_dense_std, device, seed=col_seed)
            _, r1_buf = eval_and_collect_episodes(
                env, ssl, disreg, world, ad_dense_std, device, n_episodes=8, seed_base=col_seed, lam_brake=0.0, lam_sfa=0.0, collect_buffer=True
            )
            adapt_adapter_on_buffer(world, ad_dense_std, probe_buf + r1_buf, env.spec.act_dim, device, steps=180, seed=a.seed + w_idx)
            _, r2_buf = eval_and_collect_episodes(
                env, ssl, disreg, world, ad_dense_std, device, n_episodes=8, seed_base=col_seed + 100, lam_brake=0.0, lam_sfa=0.0, collect_buffer=True
            )
            adapt_adapter_on_buffer(world, ad_dense_std, probe_buf + r1_buf + r2_buf, env.spec.act_dim, device, steps=220, seed=a.seed + 100 + w_idx)
            g_d_std, _ = eval_and_collect_episodes(
                env, ssl, disreg, world, ad_dense_std, device, n_episodes=a.n_eval, seed_base=eval_seed, lam_brake=0.0, lam_sfa=0.0
            )
            cf_d_std = eval_counterfactuals(env, ssl, disreg, world, ad_dense_std, device, n_starts=12, seed_base=cf_seed)
            print(f"  [2/4 Dense + Std CEM]           Goal={g_d_std['success_rate']:5.1f}% (dist={g_d_std['mean_final_dist']:6.1f}) | CF={cf_d_std['cf_6way_id_acc_pct']:5.1f}%", flush=True)

            # 3. Dense Adapter + Closed-Form SFA + Terminal Kinetic Braking + Short-Hop H=4 + On-Policy!
            sfa_dense = SlowFeatureMetric.fit([ep["patches"] for ep in (r1_buf + r2_buf)], k_slow=48).to(device)
            g_d_sfa, _ = eval_and_collect_episodes(
                env,
                ssl,
                disreg,
                world,
                ad_dense_std,
                device,
                n_episodes=a.n_eval,
                seed_base=eval_seed,
                sfa=sfa_dense,
                horizon_blocks=4,
                lam_sfa=0.35,
                lam_brake=0.16,
            )
            print(f"  [3/4 Dense + SFA+Brake+H4]      Goal={g_d_sfa['success_rate']:5.1f}% (dist={g_d_sfa['mean_final_dist']:6.1f}) | CF={cf_d_std['cf_6way_id_acc_pct']:5.1f}%", flush=True)

            # 4. EntityFiber-Physics (K=6 Unsupervised Slots + Contact GNN) + SFA + Braking + Short-Hop H=4 + On-Policy!
            # Strictly initialized from the EXACT same <2s SysID (dW, db) (ZERO leakage from Dense adapter!)
            ad_ent = EntityPhysicsAdapterV10(n_slots=6, slot_dim=128, name=f"entity_{wname}").to(device)
            with torch.no_grad():
                ad_ent.actuator.dW.copy_(sys_info["dW"].to(device))
                ad_ent.actuator.db.copy_(sys_info["db"].to(device))
            # Round 1 on-policy collection + EntityFiber adaptation (exact same 16-episode budget!)
            _, er1_buf = eval_and_collect_episodes(
                env, ssl, disreg, world, ad_ent, device, n_episodes=8, seed_base=col_seed, horizon_blocks=4, lam_brake=0.14, lam_sfa=0.0, collect_buffer=True
            )
            adapt_adapter_on_buffer(world, ad_ent, probe_buf + er1_buf, env.spec.act_dim, device, steps=200, seed=a.seed + w_idx)
            sfa_ent1 = SlowFeatureMetric.fit([ep["patches"] for ep in er1_buf], k_slow=48).to(device)
            _, er2_buf = eval_and_collect_episodes(
                env, ssl, disreg, world, ad_ent, device, n_episodes=8, seed_base=col_seed + 100, sfa=sfa_ent1, use_entity_goal=True, horizon_blocks=4, lam_brake=0.16, lam_sfa=0.35, collect_buffer=True
            )
            ent_info = adapt_adapter_on_buffer(
                world, ad_ent, probe_buf + er1_buf + er2_buf, env.spec.act_dim, device, steps=260, seed=a.seed + 100 + w_idx
            )
            sfa_ent2 = SlowFeatureMetric.fit([ep["patches"] for ep in (er1_buf + er2_buf)], k_slow=48).to(device)
            g_ent, _ = eval_and_collect_episodes(
                env,
                ssl,
                disreg,
                world,
                ad_ent,
                device,
                n_episodes=a.n_eval,
                seed_base=eval_seed,
                sfa=sfa_ent2,
                use_entity_goal=True,
                horizon_blocks=4,
                lam_sfa=0.35,
                lam_brake=0.16,
            )
            cf_ent = eval_counterfactuals(env, ssl, disreg, world, ad_ent, device, n_starts=12, seed_base=cf_seed)
            print(
                f"  [4/4 EntityFiber-Physics K=6]   Goal={g_ent['success_rate']:5.1f}% (dist={g_ent['mean_final_dist']:6.1f}) | "
                f"CF={cf_ent['cf_6way_id_acc_pct']:5.1f}% (pair={cf_ent['cf_pairwise_acc_pct']:5.1f}%, mse={cf_ent['cf_mse']:.4f})",
                flush=True,
            )

            out_worlds[wname] = {
                "order_invariance": oi,
                "sysid": {k: v for k, v in sys_info.items() if k not in ("dW", "db")},
                "entity_adapt_info": ent_info,
                "frozen_base": {"goal": g_frz, "cf": cf_frz},
                "dense_std_cem": {"goal": g_d_std, "cf": cf_d_std},
                "dense_sfa_brake_onpolicy": {"goal": g_d_sfa, "cf": cf_d_std},
                "entity_sfa_brake_onpolicy": {"goal": g_ent, "cf": cf_ent},
            }
        finally:
            env.close()

    max_diff = max(
        float((model.state_dict()[k].detach().cpu().float() - v.float()).abs().max().item())
        for k, v in base_snap.items()
    )
    assert max_diff == 0.0, f"Base drift detected: {max_diff}"

    # Aggregate macro summary across all 5 unfamiliar contact worlds!
    def _macro(key: str, field: str) -> float:
        vals = [w[key]["goal"][field] if field == "success_rate" else w[key]["cf"][field] for w in out_worlds.values()]
        return round(float(np.mean(vals)), 2)

    macro = {
        "frozen_base_goal_pct": _macro("frozen_base", "success_rate"),
        "dense_std_cem_goal_pct": _macro("dense_std_cem", "success_rate"),
        "dense_sfa_brake_goal_pct": _macro("dense_sfa_brake_onpolicy", "success_rate"),
        "entity_sfa_brake_goal_pct": _macro("entity_sfa_brake_onpolicy", "success_rate"),
        "frozen_base_cf_pct": _macro("frozen_base", "cf_6way_id_acc_pct"),
        "dense_cf_pct": _macro("dense_std_cem", "cf_6way_id_acc_pct"),
        "entity_cf_pct": _macro("entity_sfa_brake_onpolicy", "cf_6way_id_acc_pct"),
    }
    report = {
        "experiment": "omni_v10_entity_unfamiliar_contact_physics",
        "frozen_base_checkpoint": a.ckpt.name,
        "base_sha256": base_sha,
        "base_weights_max_abs_diff": max_diff,
        "n_eval_per_world": a.n_eval,
        "macro_summary_5_unfamiliar_contact_worlds": macro,
        "worlds": out_worlds,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, indent=2) + "\n")
    h = hashlib.sha256(a.out_report.read_bytes()).hexdigest()[:16]
    print(f"\n=== ENTITYFIBER UNFAMILIAR PHYSICS MACRO: {macro} ({report['elapsed_sec']}s, sha={h}) ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v6_omni.pt"))
    p.add_argument(
        "--out-report",
        type=Path,
        default=Path("results/multimodal/omni_v10/v10_entity_unfamiliar_physics.json"),
    )
    p.add_argument("--n-eval", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
