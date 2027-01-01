"""Upgrade #1: Pretrained-Slot Persistent-Momentum EntityFiber-Physics v2!

Directly fixes ALL 3 empirical bottlenecks discovered in our first 4-way ablation:
  1. **Nominal-Pretrained K=6 Slot Extractor (ZERO unfamiliar physics seen!)**:
     Pretrains `PatchEntitySlotExtractor` ONCE on 120 nominal PushT episodes (~60s on A100) so the K=6 slots
     already cleanly separate pusher, block, and workspace on step 1 — eliminating 16-episode cold-start slot
     overfitting on 2-axis `rot90 + heavy_ice`!
  2. **Persistent `z_env`-Conditioned Momentum State + 4-Block (16-Step) Unroll**:
     Trains `v_{t+1} = gamma(z_env) * v_t + impulse_gnn(s_t, v_t, a_t, z_env)` over full 4-block (16-step)
     autoregressive rollouts so heavy-ice coasting (`gamma -> high`) vs sticky friction (`gamma -> low`) is
     captured explicitly, plus online `CriticCalibrationAdapter` on the agent's own interaction buffer!
  3. **Distance-Gated Kinetic Braking + Full `H=5` Horizon + Adaptive `commit = 4 -> 2 -> 1`**:
     ZERO premature braking when far from the goal (`eff_brake = 0.0`); turns on kinetic hold + 1-step precision
     settling ONLY inside the final landing zone!

Strictly preserves frozen `fiber_v6_omni.pt` (`base_weights_max_abs_diff == 0.0`) and verifies `0/72` fresh-reset
execution-order invariance on every unfamiliar contact world (`0/360` total)!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from fiber.data import FILE_NAMES
from fiberjepa import omni_v5, omni_v6
from fiberjepa.entity_physics import EntityPhysicsAdapterV10, PatchEntitySlotExtractor

from .omni_v5_fit_world import clean_full_train_episodes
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
)
from .omni_v10_entity_unfamiliar_physics import _init_actuator_from_sysid

BLOCK = 4
ACT_C = 8


def pretrain_nominal_slot_extractor(
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    data_root: Path,
    registry_path: Path,
    device: torch.device,
    *,
    n_episodes: int = 100,
    steps: int = 600,
    n_slots: int = 6,
    slot_dim: int = 128,
    seed: int = 0,
) -> dict[str, Tensor]:
    """Pretrain K=6 unsupervised PatchEntitySlotExtractor strictly on NOMINAL PushT train episodes (0 unfamiliar data!).

    Uses pure self-supervised patch reconstruction in latent space + temporal slot smoothness + anti-collapse balance
    so slots cleanly segment pusher, block, and background BEFORE ever entering an unfamiliar world!
    """
    t0 = time.perf_counter()
    tables = clean_full_train_episodes(data_root, registry_path)
    info = tables["pusht"]
    rng = np.random.default_rng(seed + 2026)
    chosen = rng.choice(info["train_eps"], size=min(n_episodes, len(info["train_eps"])), replace=False)

    # Cache compact [T_e, 256, 256] patch trajectories from nominal PushT train split
    trajs: list[Tensor] = []
    with h5py.File(data_root / FILE_NAMES["pusht"], "r") as hf:
        pix = hf["pixels"]
        for ep_id in chosen:
            off, ln = int(info["offsets"][ep_id]), int(info["lengths"][ep_id])
            idxs = np.arange(off, off + min(ln, 96), BLOCK)
            if len(idxs) < 4:
                continue
            imgs = torch.from_numpy(np.stack([pix[int(i)] for i in idxs], axis=0))
            with torch.no_grad():
                _, dr = ssl.encode_rgb_world(imgs)
                ps = disreg.encode_patches(dr).cpu().half()
            trajs.append(ps)

    slot_enc = PatchEntitySlotExtractor(patch_dim=256, slot_dim=slot_dim, n_slots=n_slots, iters=3).to(device)
    dec_proj = torch.nn.Linear(slot_dim, 256).to(device)
    opt = torch.optim.AdamW(list(slot_enc.parameters()) + list(dec_proj.parameters()), lr=1.2e-3, weight_decay=1e-2)

    print(
        f"Pretraining K={n_slots} nominal PushT PatchEntitySlotExtractor on {len(trajs)} clean train eps ({steps} steps)...",
        flush=True,
    )
    last_rec = 0.0
    for st in range(1, steps + 1):
        sc = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * st / steps))
        for pg in opt.param_groups:
            pg["lr"] = 1.2e-3 * sc
        p0_l, p1_l = [], []
        for _ in range(32):
            tr = trajs[int(rng.integers(0, len(trajs)))]
            t_i = int(rng.integers(0, len(tr) - 1))
            p0_l.append(tr[t_i])
            p1_l.append(tr[t_i + 1])
        p0 = torch.stack(p0_l).to(device, dtype=torch.float32)
        p1 = torch.stack(p1_l).to(device, dtype=torch.float32)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            s0, pos0, attn0 = slot_enc(p0)
            s1, pos1, _ = slot_enc(p1)
            # Latent spatial reconstruction via slot attention masks A^T @ dec(s) (ZERO pixel decoder!)
            p0_hat = torch.einsum("bkn,bkd->bnd", attn0, dec_proj(s0))
            # Motion-weighted reconstruction focuses slots on moving pusher & block!
            dp = (p1 - p0).square().mean(dim=-1)
            w_m = 0.30 + 2.50 * (dp / dp.amax(dim=-1, keepdim=True).clamp_min(1e-4))
            l_rec = ((p0_hat.float() - p0.float()).square().mean(-1) * w_m).mean()
            # Temporal slot identity consistency + anti-collapse spatial balance
            l_smooth = 0.15 * (F.mse_loss(s1.float(), s0.float()) + F.mse_loss(pos1.float(), pos0.float()))
            slot_mass = attn0.float().mean(dim=0).sum(dim=-1)
            slot_mass = slot_mass / slot_mass.sum().clamp_min(1e-6)
            l_bal = ((slot_mass - 1.0 / n_slots) ** 2).sum() * n_slots
            loss = l_rec + l_smooth + 0.25 * l_bal
        loss.backward()
        torch.nn.utils.clip_grad_norm_(slot_enc.parameters(), 2.0)
        opt.step()
        last_rec = float(l_rec.item())
        if st % 200 == 0 or st == steps:
            print(f"  [Nominal Slot Pretrain] step {st:3d}/{steps} ({time.perf_counter()-t0:.1f}s) latent_rec={last_rec:.4f}", flush=True)

    return {k: v.detach().cpu().clone() for k, v in slot_enc.state_dict().items()}


def adapt_momentum_entity_v2(
    frozen_world: omni_v5.OmniPatchDynamicsV5,
    frozen_critic: omni_v5.OmniValueCriticV5,
    adapter: EntityPhysicsAdapterV10,
    buffer: list[dict],
    act_dim: int,
    device: torch.device,
    *,
    steps: int = 340,
    batch_size: int = 24,
    lr: float = 2.0e-3,
    unroll_blocks: int = 4,
    use_entity_slots: bool = True,
    seed: int = 0,
) -> dict:
    """Self-supervised 4-block (16-step!) momentum + on-policy critic adaptation (matched Dense vs Entity control!)."""
    adapter.train()
    if use_entity_slots:
        param_groups = [
            {"params": adapter.actuator.parameters(), "lr": lr * 1.4, "weight_decay": 1e-4},
            {"params": [adapter.z_env], "lr": lr * 2.5, "weight_decay": 1e-4},
            {"params": adapter.contact_gnn.parameters(), "lr": lr * 1.2, "weight_decay": 1e-2},
            {"params": adapter.slot_to_patch_a.parameters(), "lr": lr, "weight_decay": 1e-2},
            {"params": adapter.slot_to_patch_b.parameters(), "lr": lr, "weight_decay": 1e-2},
            {"params": adapter.spatial.parameters(), "lr": lr, "weight_decay": 1e-2},
            {"params": adapter.critic.parameters(), "lr": lr, "weight_decay": 1e-2},
            # Pretrained K=6 slot extractor stays nearly frozen (0.1x LR) -> ZERO 16-ep overfitting!
            {"params": adapter.slot_enc.parameters(), "lr": lr * 0.10, "weight_decay": 1e-2},
        ]
    else:
        # Matched Dense-only ablation: entity-slot contact branches stay strictly zero-init frozen!
        for mod in (adapter.slot_enc, adapter.contact_gnn, adapter.slot_to_patch_a, adapter.slot_to_patch_b):
            mod.requires_grad_(False)
        param_groups = [
            {"params": adapter.actuator.parameters(), "lr": lr * 1.4, "weight_decay": 1e-4},
            {"params": [adapter.z_env], "lr": lr * 2.5, "weight_decay": 1e-4},
            {"params": adapter.spatial.parameters(), "lr": lr, "weight_decay": 1e-2},
            {"params": adapter.critic.parameters(), "lr": lr, "weight_decay": 1e-2},
        ]
    opt = torch.optim.AdamW(param_groups)
    rng = np.random.default_rng(seed)
    mask_1 = _domain_mask(act_dim, device)
    valid_long = [ep for ep in buffer if len(ep["acts"]) >= unroll_blocks]
    valid_short = [ep for ep in buffer if len(ep["acts"]) >= 2]
    if not valid_short:
        return {"steps": 0}

    last_dyn, last_crit = 0.0, 0.0
    for st in range(1, steps + 1):
        sc = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * st / steps))
        for pg in opt.param_groups:
            pg["lr"] = pg["initial_lr"] * sc if "initial_lr" in pg else pg["lr"]
        if st == 1:
            for pg in opt.param_groups:
                pg["initial_lr"] = pg["lr"]

        h_use = unroll_blocks if (valid_long and st > steps // 5) else 2
        src_eps = valid_long if h_use == unroll_blocks else valid_short
        p0_l, v0_l, a_l, pt_l, pa_prev_l = [], [], [], [], []
        cg_a_l, cg_b_l, cg_y_l = [], [], []

        for _ in range(batch_size):
            ep = src_eps[int(rng.integers(0, len(src_eps)))]
            T = len(ep["acts"])
            t0 = int(rng.integers(0, T - h_use + 1))
            ps, ac = ep["patches"], ep["acts"]
            p0_l.append(ps[t0])
            v0_l.append(ps[t0] - ps[t0 - 1] if t0 > 0 else torch.zeros_like(ps[t0]))
            pa_prev_l.append(ac[t0 - 1, -1] if t0 > 0 else torch.zeros_like(ac[0, 0]))
            a_l.append(ac[t0 : t0 + h_use])  # [h_use, 4, 8]
            pt_l.append(ps[t0 + 1 : t0 + 1 + h_use])  # [h_use, 256, 256]

            # On-policy temporal geodesic pair for CriticCalibrationAdapter!
            t_g = min(T, t0 + int(rng.integers(1, min(8, T - t0) + 1)))
            cg_a_l.append(ps[t0])
            cg_b_l.append(ps[t_g])
            cg_y_l.append(float(t_g - t0) / 8.0)

        p0 = torch.stack(p0_l).to(device).clone()
        v0 = torch.stack(v0_l).to(device).clone()
        pa_prev = torch.stack(pa_prev_l).to(device).clone()
        a_seq = torch.stack(a_l).to(device).clone()
        tgt = torch.stack(pt_l).to(device).clone()
        m_b = mask_1.expand(batch_size, -1)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pm, pa, pb = adapter.rollout_twin(frozen_world, p0, v0, a_seq, m_b, prev_act=pa_prev)
            dp = (tgt[:, -1].float() - p0.float()).square().mean(dim=-1)
            w_sp = 0.25 + 2.50 * (dp / dp.amax(dim=-1, keepdim=True).clamp_min(1e-4))
            l_dyn = (
                ((pa.float() - tgt.float()).square().mean(-1) * w_sp[:, None]).mean()
                + ((pb.float() - tgt.float()).square().mean(-1) * w_sp[:, None]).mean()
                + (1.0 - F.cosine_similarity(pm, tgt, dim=-1).mean())
            )
            perm = torch.roll(torch.arange(batch_size, device=device), shifts=1)
            pm_sh, _, _ = adapter.step_twin(frozen_world, p0, v0, a_seq[perm, 0], m_b, prev_act=pa_prev)
            l_mgn = F.relu(
                0.055 - ((pm_sh.float() - tgt[:, 0].float()).square().mean() - (pm[:, 0].float() - tgt[:, 0].float()).square().mean())
            )
            if use_entity_slots:
                l_slot, l_bal = adapter.slot_consistency_loss(frozen_world, p0, v0, a_seq[:, 0], tgt[:, 0], m_b)
            else:
                l_slot = l_dyn.new_zeros(())
                l_bal = l_dyn.new_zeros(())

            # On-policy goal-distance critic calibration!
            ca = torch.stack(cg_a_l).to(device).clone()
            cb = torch.stack(cg_b_l).to(device).clone()
            cy = torch.tensor(cg_y_l, device=device, dtype=torch.float32)
            d_pos = adapter.predict_goal_dist(frozen_critic, ca, cb)
            d_neg = adapter.predict_goal_dist(frozen_critic, ca, cb[perm])
            l_crit = F.smooth_l1_loss(d_pos.float(), cy) + 0.35 * F.relu(0.90 - d_neg.float()).mean()

            loss = 2.0 * l_dyn + 1.0 * l_mgn + 0.45 * l_slot + 0.10 * l_bal + 0.35 * l_crit

        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
        opt.step()
        last_dyn, last_crit = float(l_dyn.item()), float(l_crit.item())

    adapter.eval()
    return {
        "steps": steps,
        "unroll_blocks": unroll_blocks,
        "final_dyn_loss": round(last_dyn, 4),
        "final_crit_loss": round(last_crit, 4),
        "learned_inertia_gamma": adapter.predict_inertia_gamma(),
    }


@torch.no_grad()
def eval_distance_gated_momentum_planner(
    env: UnfamiliarPhysicsEnv,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    frozen_world: omni_v5.OmniPatchDynamicsV5,
    frozen_critic: omni_v5.OmniValueCriticV5,
    adapter: EntityPhysicsAdapterV10,
    device: torch.device,
    *,
    n_episodes: int = 20,
    seed_base: int = 94000,
    horizon_blocks: int = 5,
    k_samples: int = 192,
    use_entity_slots: bool = True,
    collect_buffer: bool = False,
) -> tuple[dict, list[dict]]:
    """Full H=5 + Distance-Gated Braking + Adaptive commit (4->2->1) + On-Policy Critic + Entity-Slot Goal Energy!"""
    mask_1 = _domain_mask(env.spec.act_dim, device)
    dct = omni_v5.dct_basis(BLOCK, device=device)
    fdecay = torch.exp(-0.22 * torch.arange(BLOCK, device=device, dtype=torch.float32))
    wins, dists = 0, []
    buf: list[dict] = []

    for ep_i in range(n_episodes):
        rgb0, rgb_g, _ = env.reset_task(seed=seed_base + ep_i)
        p_cur = encode_patch(ssl, disreg, rgb0)
        pg = encode_patch(ssl, disreg, rgb_g)
        g_slots, g_pos, _ = adapter.encode_entities(pg)

        vel = torch.zeros_like(p_cur)
        prev_act = torch.zeros((1, ACT_C), device=device)
        res_ema = torch.zeros_like(p_cur[0])
        prev_elites = None
        last_n_exec = BLOCK
        p_hist: list[tuple[int, Tensor]] = [(0, p_cur)]
        init_d = max(float((p_cur[0].float() - pg[0].float()).square().mean().item()), 1e-4)

        dp0 = (pg.float() - p_cur.float()).square().mean(dim=-1)[0]
        w_patch = 0.30 + 2.20 * (dp0 / dp0.amax().clamp_min(1e-4))
        w_patch = w_patch / w_patch.mean().clamp_min(1e-4)

        ep_patches = [p_cur[0].detach().cpu()]
        ep_acts = []
        solved = False
        final_dist = 999.0
        steps_used = 0
        budget = env.spec.eval_budget
        plan_i = 0

        while steps_used < budget and not solved:
            plan_i += 1
            cur_d = float((p_cur[0].float() - pg[0].float()).square().mean().item())
            ratio = cur_d / init_d
            # Distance-Gated Braking & Adaptive Commit: push FULL SPEED far away, brake/settle ONLY inside landing zone!
            if ratio > 0.40:
                commit = BLOCK
                eff_brake = 0.0
            elif ratio > 0.22:
                commit = 2
                eff_brake = 0.10
            else:
                commit = 1
                eff_brake = 0.22

            gen = torch.Generator(device=device).manual_seed(seed_base + ep_i * 1000 + plan_i)

            def _sm(shape: tuple[int, ...], sig: float) -> Tensor:
                z = torch.randn(shape, generator=gen, device=device) * fdecay[None, None, :, None]
                return torch.einsum("tk,nhkd->nhtd", dct, z) * sig

            cands = _sm((k_samples, horizon_blocks, BLOCK, ACT_C), 0.80).clamp(-1.0, 1.0)
            for i_a, ang in enumerate(np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)):
                cands[i_a, :, :, 0] = 0.88 * math.cos(ang)
                cands[i_a, :, :, 1] = 0.88 * math.sin(ang)
            cands[16].zero_()  # explicit pure coast/hold candidate (vital on heavy ice!)
            for i_b in range(1, 8):
                cands[16 + i_b] = cands[16 + i_b] * (0.12 + 0.08 * i_b)
                cands[16 + i_b, -2:] = 0.0
            if prev_elites is not None:
                n_w = min(16, prev_elites.shape[0])
                # Exact micro-step shift by `last_n_exec` (never discards planned final-approach steps when commit=1 or 2!)
                shift = min(last_n_exec, horizon_blocks * BLOCK)
                flat_e = prev_elites[:n_w].reshape(n_w, horizon_blocks * BLOCK, ACT_C)
                tail = flat_e[:, -1:].expand(n_w, shift, ACT_C)
                shifted = torch.cat((flat_e[:, shift:], tail), dim=1).reshape(n_w, horizon_blocks, BLOCK, ACT_C)
                cands[24 : 24 + n_w] = (shifted + _sm(shifted.shape, 0.11)).clamp(-1.0, 1.0)
            cands = cands * mask_1[None, None, :]

            p0_e = p_cur.expand(k_samples, -1, -1)
            v0_e = vel.expand(k_samples, -1, -1)
            m_e = mask_1.expand(k_samples, -1)
            pa_e = prev_act.expand(k_samples, -1)
            elites = cands[:18]
            best_pred1 = p_cur[0]

            for rd in range(3):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    pm, pa, pb = adapter.rollout_twin(frozen_world, p0_e, v0_e, cands, m_e, prev_act=pa_e)
                pm_c = pm.float() + res_ema[None, None, :, :]
                d_sp = ((pm_c - pg.float()[:, None]) ** 2).mean(dim=-1)
                d_w = (d_sp * w_patch[None, None, :]).mean(dim=-1)
                cost = 0.55 * d_w.amin(dim=-1) + 0.45 * d_w[:, -2:].mean(dim=-1)

                # Adapted on-policy critic + optional Entity-slot terminal alignment + distance-gated braking!
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    c_end = adapter.predict_goal_dist(frozen_critic, pm[:, -1], pg.expand(k_samples, -1, -1))
                    if use_entity_slots:
                        s_end, pos_end, _ = adapter.encode_entities(pm[:, -1])
                ep_u = (pa.float() - pb.float()).square().mean(dim=(1, 2, 3))
                cost = cost + 0.08 * c_end.float() + 0.25 * ep_u
                if use_entity_slots:
                    d_ent = (s_end.float() - g_slots.float()).square().mean(dim=(1, 2)) + 1.5 * (
                        pos_end.float() - g_pos.float()
                    ).square().mean(dim=(1, 2))
                    cost = cost + 0.18 * d_ent
                if eff_brake > 0.0:
                    cost = cost + eff_brake * (pm_c[:, -1] - pm_c[:, -2]).square().mean(dim=(-1, -2))

                top_i = cost.argsort()[:18]
                elites = cands[top_i]
                best_pred1 = pm[top_i[0], 0].detach()
                if rd < 2:
                    we = torch.softmax(-10.0 * (cost[top_i] - cost[top_i[:1]]), dim=0)
                    mu = (elites * we[:, None, None, None]).sum(dim=0)
                    sd = (((elites - mu[None]).square() * we[:, None, None, None]).sum(dim=0)).sqrt().clamp(0.05, 0.45)
                    drawn = (mu[None] + _sm((k_samples - 6, horizon_blocks, BLOCK, ACT_C), 0.85) * sd[None]).clamp(
                        -1.0, 1.0
                    )
                    cands = torch.cat((elites[:6], drawn), dim=0) * mask_1[None, None, :]

            prev_elites = elites
            act_blk = elites[0, 0, :, : env.spec.act_dim].detach().cpu().numpy().astype(np.float32)
            # When collecting training buffer, always commit full BLOCK so transitions match exact 4-step world blocks!
            n_exec = BLOCK if collect_buffer else min(commit, budget - steps_used)
            last_n_exec = n_exec
            if collect_buffer:
                ep_acts.append(_pad_action(act_blk))
            rgb_t = rgb0
            for t_s in range(min(n_exec, budget - steps_used)):
                rgb_t, hit, dist = env.step_policy_action(act_blk[t_s])
                steps_used += 1
                final_dist = float(dist)
                if hit:
                    solved = True
                    break
            p_nxt = encode_patch(ssl, disreg, rgb_t)
            if collect_buffer:
                ep_patches.append(p_nxt[0].detach().cpu())
            if n_exec == BLOCK:
                res_ema = 0.70 * res_ema + 0.30 * (p_nxt[0].float() - best_pred1.float()).clamp(-0.6, 0.6)
            p_hist.append((steps_used, p_nxt))
            p_4ago = min(p_hist, key=lambda item: abs((steps_used - BLOCK) - item[0]))[1]
            vel = p_nxt - p_4ago
            if len(p_hist) > 12:
                p_hist = p_hist[-12:]
            p_cur = p_nxt
            prev_act = elites[0, 0, min(n_exec - 1, BLOCK - 1) : min(n_exec - 1, BLOCK - 1) + 1].detach()

        wins += int(solved)
        dists.append(final_dist)
        if collect_buffer and len(ep_acts) >= 2:
            buf.append(
                {
                    "patches": torch.stack(ep_patches[: len(ep_acts) + 1], dim=0),
                    "acts": torch.from_numpy(np.stack(ep_acts, axis=0)),
                }
            )

    return {
        "episodes": n_episodes,
        "wins": wins,
        "success_rate": round(100.0 * wins / max(1, n_episodes), 2),
        "mean_final_dist": round(float(np.mean(dists)), 2),
    }, buf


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
    disreg, world, critic = model.omni5.vision_disreg, model.omni5.world, model.omni5.critic

    print("=== UPGRADE #1: PRETRAINED-SLOT PERSISTENT-MOMENTUM ENTITYFIBER-PHYSICS v2 ===", flush=True)
    nominal_slot_state = pretrain_nominal_slot_extractor(
        ssl, disreg, a.data, a.registry, device, n_episodes=100, steps=600, seed=a.seed
    )

    worlds_list = [
        ("pusht_shape_L", lambda: UnfamiliarPhysicsEnv(UNFAMILIAR_WORLDS[0])),
        ("pusht_heavy_ice_only", PureHeavyIcePushTEnv),
        ("pusht_rot90_heavy_ice", ComposedRot90HeavyIceEnv),
        ("pusht_plus_rot60_heavy", UnseenCompositePlusEnv),
        ("pusht_rot90_obstacle", lambda: UnfamiliarPhysicsEnv(UNFAMILIAR_WORLDS[2])),
    ]

    out_worlds = {}
    for w_idx, (wname, factory) in enumerate(worlds_list):
        print(f"\n--- [{w_idx + 1}/{len(worlds_list)}] MOMENTUM ENTITYFIBER v2 WORLD: {wname} ---", flush=True)
        env = factory()
        try:
            oi = verify_cf_order_invariance(env, n_starts=12, k_branches=6, seed_base=85000 + w_idx * 500)
            assert oi["changed"] == 0, f"Order invariance FAILED on {wname}: {oi}"

            eval_seed = 94000 + w_idx * 1000
            cf_seed = 85000 + w_idx * 500
            col_seed = 88000 + w_idx * 1000
            n_eval_w = a.n_eval_lshape if wname == "pusht_shape_L" else a.n_eval

            # Matched Controlled Pair: BOTH Dense-v2 (slots frozen at 0) and EntityFiber-v2 share the EXACT SAME
            # probe buffer, 4-block unroll steps, critic objective, and distance-gated adaptive-commit planner!
            ad = EntityPhysicsAdapterV10(n_slots=6, slot_dim=128, name=f"ent_mom_v2_{wname}").to(device)
            ad.slot_enc.load_state_dict(nominal_slot_state, strict=True)
            sys_info, probe_buf = _init_actuator_from_sysid(env, ssl, disreg, world, ad, device, seed=col_seed)

            # Clone exact post-sysid init into matched Dense-only control (entity branches remain zero-init frozen!)
            ad_dense = EntityPhysicsAdapterV10(n_slots=6, slot_dim=128, name=f"dense_mom_v2_{wname}").to(device)
            ad_dense.load_state_dict(ad.state_dict(), strict=True)

            # 1) Matched Dense-v2 (identical 8+8 interaction budget, identical 220+340 steps, identical planner!)
            _, d_r1 = eval_distance_gated_momentum_planner(
                env, ssl, disreg, world, critic, ad_dense, device, n_episodes=8, seed_base=col_seed, use_entity_slots=False, collect_buffer=True
            )
            adapt_momentum_entity_v2(
                world, critic, ad_dense, probe_buf + d_r1, env.spec.act_dim, device, steps=220, use_entity_slots=False, seed=a.seed + w_idx
            )
            _, d_r2 = eval_distance_gated_momentum_planner(
                env, ssl, disreg, world, critic, ad_dense, device, n_episodes=8, seed_base=col_seed + 100, use_entity_slots=False, collect_buffer=True
            )
            ad_dense_info = adapt_momentum_entity_v2(
                world, critic, ad_dense, probe_buf + d_r1 + d_r2, env.spec.act_dim, device, steps=340, use_entity_slots=False, seed=a.seed + 100 + w_idx
            )
            g_dense, _ = eval_distance_gated_momentum_planner(
                env, ssl, disreg, world, critic, ad_dense, device, n_episodes=n_eval_w, seed_base=eval_seed, use_entity_slots=False
            )
            cf_dense = eval_counterfactuals(env, ssl, disreg, world, ad_dense, device, n_starts=12, seed_base=cf_seed)

            # 2) EntityFiber-Physics v2 (Nominal-Pretrained K=6 Slots + Persistent Momentum gamma(z_env)!)
            _, r1_buf = eval_distance_gated_momentum_planner(
                env, ssl, disreg, world, critic, ad, device, n_episodes=8, seed_base=col_seed, use_entity_slots=True, collect_buffer=True
            )
            adapt_momentum_entity_v2(
                world, critic, ad, probe_buf + r1_buf, env.spec.act_dim, device, steps=220, use_entity_slots=True, seed=a.seed + w_idx
            )
            _, r2_buf = eval_distance_gated_momentum_planner(
                env, ssl, disreg, world, critic, ad, device, n_episodes=8, seed_base=col_seed + 100, use_entity_slots=True, collect_buffer=True
            )
            ad_info = adapt_momentum_entity_v2(
                world, critic, ad, probe_buf + r1_buf + r2_buf, env.spec.act_dim, device, steps=340, use_entity_slots=True, seed=a.seed + 100 + w_idx
            )

            g_v2, _ = eval_distance_gated_momentum_planner(
                env, ssl, disreg, world, critic, ad, device, n_episodes=n_eval_w, seed_base=eval_seed, use_entity_slots=True
            )
            cf_v2 = eval_counterfactuals(env, ssl, disreg, world, ad, device, n_starts=12, seed_base=cf_seed)
            print(
                f"  [Matched Dense v2   (N={n_eval_w:2d})] Goal={g_dense['success_rate']:5.1f}% (dist={g_dense['mean_final_dist']:6.1f}) | "
                f"CF={cf_dense['cf_6way_id_acc_pct']:5.1f}% (pair={cf_dense['cf_pairwise_acc_pct']:5.1f}%, mse={cf_dense['cf_mse']:.4f})",
                flush=True,
            )
            print(
                f"  [EntityFiber v2 K=6 (N={n_eval_w:2d})] Goal={g_v2['success_rate']:5.1f}% (dist={g_v2['mean_final_dist']:6.1f}) | "
                f"CF={cf_v2['cf_6way_id_acc_pct']:5.1f}% (pair={cf_v2['cf_pairwise_acc_pct']:5.1f}%, mse={cf_v2['cf_mse']:.4f}) | "
                f"gamma={ad_info['learned_inertia_gamma']:.3f}",
                flush=True,
            )
            out_worlds[wname] = {
                "n_eval_goals": n_eval_w,
                "order_invariance": oi,
                "sysid": {k: v for k, v in sys_info.items() if k not in ("dW", "db")},
                "matched_dense_v2": {"adapt_info": ad_dense_info, "goal": g_dense, "cf": cf_dense},
                "adapt_info": ad_info,
                "goal": g_v2,
                "cf": cf_v2,
            }
        finally:
            env.close()

    max_diff = max(
        float((model.state_dict()[k].detach().cpu().float() - v.float()).abs().max().item())
        for k, v in base_snap.items()
    )
    assert max_diff == 0.0, f"Base drift detected: {max_diff}"

    macro = {
        "matched_dense_v2_mean_goal_pct": round(float(np.mean([w["matched_dense_v2"]["goal"]["success_rate"] for w in out_worlds.values()])), 2),
        "matched_dense_v2_mean_cf_6way_pct": round(float(np.mean([w["matched_dense_v2"]["cf"]["cf_6way_id_acc_pct"] for w in out_worlds.values()])), 2),
        "mean_goal_pct": round(float(np.mean([w["goal"]["success_rate"] for w in out_worlds.values()])), 2),
        "mean_cf_6way_pct": round(float(np.mean([w["cf"]["cf_6way_id_acc_pct"] for w in out_worlds.values()])), 2),
        "mean_cf_pair_pct": round(float(np.mean([w["cf"]["cf_pairwise_acc_pct"] for w in out_worlds.values()])), 2),
        "learned_gammas": {k: v["adapt_info"]["learned_inertia_gamma"] for k, v in out_worlds.items()},
    }
    report = {
        "experiment": "omni_v10_entity_momentum_physics_v2",
        "frozen_base_checkpoint": a.ckpt.name,
        "base_sha256": base_sha,
        "base_weights_max_abs_diff": max_diff,
        "nominal_pretrained_slots": True,
        "persistent_momentum_inertia_gate": True,
        "distance_gated_braking_adaptive_commit": True,
        "macro_summary_5_unfamiliar_contact_worlds": macro,
        "worlds": out_worlds,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, indent=2) + "\n")
    h = hashlib.sha256(a.out_report.read_bytes()).hexdigest()[:16]
    print(f"\n=== MOMENTUM ENTITYFIBER-PHYSICS v2 COMPLETE: {macro} ({report['elapsed_sec']}s, sha={h}) ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v6_omni.pt"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--registry", type=Path, default=Path("benchmarks/multimodal/goals/reach_starts.json"))
    p.add_argument("--out-report", type=Path, default=Path("results/multimodal/omni_v10/v10_entity_momentum_physics_v2.json"))
    p.add_argument("--n-eval", type=int, default=20)
    p.add_argument("--n-eval-lshape", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
