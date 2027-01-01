"""Upgrade #4: World-Model Imagination Self-Distillation for 100% From-Scratch EntityFiber-JEPA v2.

Turns the 12.92M-parameter from-scratch `EntityFiber-JEPA v2` (`95.33%` CEM, `L3 Push = 88.0%`) into an
ultra-fast `<10 ms` System-1 Direct controller AND `<250 ms` FastGuard controller WITHOUT changing a single
weight of the encoder, slot extractor, contact GNN, or twin dynamics (`world_model_max_abs_diff == 0.0`!):

  1. **Zero Simulator Queries & Zero Eval Overlap**: Samples start/goal pairs `(p_hist, p_goal)` strictly from
     offline Grid9 `train_eps` across multi-step gaps `h in [2, 24]`, oversampling broad latent-change pairs
     (purely unsupervised via patch delta spread — ZERO level IDs, ZERO object labels).
  2. **System-2 -> System-1 Latent CEM Distillation**: Because offline random walks meander (taking detours
     away from `p_goal`), standard behavioral cloning onto random actions yields ~35% Direct success.
     Instead, we run batched latent-space CEM *inside the frozen EntityFiber-JEPA v2 world model* to find
     optimal 8-step goal-reaching plans `a*_cem`, and distill `sys1_conv + sys1_head` onto the top elites!
  3. **Differentiable Latent Imagination Refinement (`l_s1_im`)**: Jointly rolls out Mode 0 through the frozen
     world model and backpropagates controllability-weighted latent goal distance + epistemic safety directly
     into `sys1_conv + sys1_head`.
  4. **Exact Preservation**: Only `sys1_conv` and `sys1_head` are updated; every encoder, history, slot,
     contact-graph, controllability, and dynamics tensor is verified bit-for-bit identical (`0.0` max diff).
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

from fiberjepa import omni_v5

from .omni_v6_grid9 import LEVEL_FILES, PUBLISHED_GRID9, _load_grid9_splits
from .omni_v7_grid9_scratch_v4 import N_TOK
from .omni_v7_grid9_scratch_v5 import evaluate_grid9_scratch_v5
from .omni_v10_entity_grid9_v2 import Grid9EntityFiberV2Model


@torch.no_grad()
def _latent_cem_teacher(
    model: Grid9EntityFiberV2Model,
    p0: Tensor,
    vel0: Tensor,
    h_ctx: Tensor,
    p_goal: Tensor,
    w_ctrl: Tensor,
    s1_modes: Tensor,
    base_dirs: Tensor,
    *,
    horizon: int = 8,
    num_samples: int = 128,
    n_steps: int = 4,
) -> tuple[Tensor, Tensor]:
    """Run batched pure-imagination CEM inside the frozen EntityFiber-JEPA v2 world model.

    Returns:
      elites_top: [B, 8, horizon, 2] top-8 lowest-cost imagined action sequences (index 0 = best plan)
      best_cost:  [B] lowest imagined cost for weighting high-confidence plans
    """
    ba = p0.shape[0]
    device = p0.device
    K = num_samples
    n_m = s1_modes.shape[1]
    n_s1 = min(24, K // 4)

    cands = torch.empty((ba, K, horizon, 2), device=device, dtype=torch.float32)
    cands[:, :n_m] = s1_modes[:, :, :horizon].float()
    rep_n = (n_s1 - n_m + n_m - 1) // n_m
    s1_aug = s1_modes[:, :, :horizon].float().repeat(1, rep_n, 1, 1)[:, : n_s1 - n_m]
    cands[:, n_m:n_s1] = (s1_aug + 0.35 * torch.randn_like(s1_aug)).clamp(-1.0, 1.0)

    n_rem = K - n_s1
    n_smooth = n_rem // 2
    dct = omni_v5.dct_basis(horizon, device=device)
    fdecay = torch.exp(-0.35 * torch.arange(horizon, device=device, dtype=torch.float32))
    z_f = torch.randn((ba, n_smooth, horizon, 2), device=device) * fdecay[None, None, :, None]
    sm_traj = torch.einsum("tk,bnkd->bntd", dct, z_f)
    sd_sm = sm_traj.std(dim=-2, keepdim=True, unbiased=False).clamp_min(1e-4)
    cands[:, n_s1 : n_s1 + n_smooth] = (sm_traj / sd_sm * 0.85).clamp(-1.0, 1.0)
    rand_dirs = base_dirs[torch.randint(0, 5, (ba, n_rem - n_smooth, horizon), device=device)]
    cands[:, n_s1 + n_smooth :] = (rand_dirs + 0.18 * torch.randn_like(rand_dirs)).clamp(-1.0, 1.0)

    p0_exp = p0[:, None].expand(ba, K, N_TOK, -1).reshape(ba * K, N_TOK, -1)
    vel_exp = vel0[:, None].expand(ba, K, N_TOK, -1).reshape(ba * K, N_TOK, -1)
    hc_exp = h_ctx[:, None].expand(ba, K, -1).reshape(ba * K, -1)
    pg_flat = p_goal[:, None].expand(ba, K, N_TOK, -1).reshape(ba * K, N_TOK, -1)
    wc_flat = w_ctrl[:, None].expand(ba, K, N_TOK).reshape(ba * K, N_TOK)
    b_ar = torch.arange(ba, device=device)[:, None]
    elites_n = max(16, K // 8)
    elites = cands[:, :8]
    best_cost = torch.zeros((ba,), device=device)

    for r in range(n_steps):
        c_flat = cands.reshape(ba * K, horizon, 2)
        chunk = 2048
        d_min_l, d_end_l, ep_u_l = [], [], []
        for ci in range(0, ba * K, chunk):
            sl = slice(ci, ci + chunk)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pr_m, pr_a, pr_b = model.rollout_twin(p0_exp[sl], vel_exp[sl], c_flat[sl], hc_exp[sl])
            pm_f = pr_m.float()
            ep_u_l.append((pr_a.float() - pr_b.float()).square().mean(dim=(-1, -2, -3)))
            dh = ((pm_f - pg_flat[sl, None]).square().mean(dim=-1) * wc_flat[sl, None]).mean(-1)
            d_min_l.append(dh.amin(dim=-1))
            d_end_l.append(dh[:, -1])
        d_min = torch.cat(d_min_l).reshape(ba, K)
        d_end = torch.cat(d_end_l).reshape(ba, K)
        ep_u = torch.cat(ep_u_l).reshape(ba, K)

        cost = d_min + 0.30 * d_end + 0.25 * ep_u
        top_idx = cost.argsort(dim=1)[:, :elites_n]
        elites = cands[b_ar, top_idx]
        best_cost = cost[b_ar, top_idx[:, :1]].squeeze(1)
        if r + 1 < n_steps:
            c_top = cost[b_ar, top_idx]
            w_e = torch.softmax(-12.0 * (c_top - c_top[:, :1]), dim=-1)
            mu = (elites * w_e[:, :, None, None]).sum(dim=1)
            sd = (((elites - mu[:, None]).square() * w_e[:, :, None, None]).sum(dim=1)).sqrt().clamp(0.12, 0.85)
            n_keep = min(8, elites_n)
            drawn = (mu[:, None] + torch.randn((ba, K - n_keep, horizon, 2), device=device) * sd[:, None]).clamp(-1.0, 1.0)
            cands = torch.cat((elites[:, :n_keep], drawn), dim=1)

    return elites[:, :8].detach(), best_cost.detach()


def distill_sys1_only(
    model: Grid9EntityFiberV2Model,
    splits: dict,
    device: torch.device,
    *,
    num_plans: int = 18000,
    plan_batch: int = 60,
    cem_samples: int = 128,
    cem_iters: int = 4,
    train_steps: int = 3600,
    train_batch: int = 192,
    lr: float = 8e-4,
    seed: int = 42,
) -> dict:
    """Freeze entire world model and distill pure-imagination CEM + imagination gradients into sys1_conv/sys1_head."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    H_hist, H_roll = 4, 8
    lvls = tuple(LEVEL_FILES.keys())

    # Snapshot every non-sys1 parameter to guarantee exact cryptographic preservation (`max_abs_diff == 0.0`).
    frozen_snap: dict[str, Tensor] = {}
    trainable_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if name.startswith("sys1_conv.") or name.startswith("sys1_head."):
            p.requires_grad_(True)
            trainable_params.append(p)
        else:
            p.requires_grad_(False)
            frozen_snap[name] = p.detach().cpu().clone()

    n_trainable = sum(p.numel() for p in trainable_params)
    n_frozen = sum(p.numel() for p in frozen_snap.values())
    print(
        f"[Distill-Sys1] Frozen world model={n_frozen:,} params | Trainable sys1={n_trainable:,} params | "
        f"Imagining {num_plans:,} CEM plans from train_eps (ZERO simulator queries, ZERO eval frames)...",
        flush=True,
    )

    model.eval()
    base_dirs = torch.tensor(
        [[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]],
        device=device,
        dtype=torch.float32,
    )

    # Phase 1: Collect pure-imagination CEM plans strictly from offline train_eps across horizons h in [2, 24]
    # Note: we cache compact latent tuples (p0, vel0, h_ctx, p_goal, w_ctrl, elites_top, plan_weight) in CPU RAM!
    buf_p0: list[Tensor] = []
    buf_vel0: list[Tensor] = []
    buf_hctx: list[Tensor] = []
    buf_pg: list[Tensor] = []
    buf_wc: list[Tensor] = []
    buf_elites: list[Tensor] = []
    buf_weights: list[Tensor] = []

    per_lvl = max(1, plan_batch // len(lvls))
    actual_pb = per_lvl * len(lvls)
    n_plan_batches = (num_plans + actual_pb - 1) // actual_pb
    t0 = time.perf_counter()

    for bi in range(1, n_plan_batches + 1):
        # Oversample 2x candidate pairs and keep the more spatially informative half (unsupervised multi-entity change!)
        pool_n = actual_pb * 2
        frames_h = np.empty((pool_n, H_hist, 72, 72, 3), dtype=np.uint8)
        frames_g = np.empty((pool_n, 72, 72, 3), dtype=np.uint8)
        acts_h = np.empty((pool_n, H_hist - 1, 2), dtype=np.float32)

        pos = 0
        for lvl in lvls:
            sp = splits[lvl]
            chosen = sp["train_eps"][rng.integers(0, len(sp["train_eps"]), size=per_lvl * 2)]
            for ep_id in chosen:
                off, L = int(sp["ep_off"][ep_id]), int(sp["ep_len"][ep_id])
                max_h = min(24, max(2, L - H_hist - 1))
                # Mix 1-step final-approach, short (2..8), medium (8..16), and long (16..24) goal gaps!
                gap = int(rng.integers(1, max_h + 1))
                t0_i = int(rng.integers(H_hist - 1, L - gap))
                if rng.random() < 0.20:
                    # Match episode-start distribution (repeated init frame + zero action history)
                    frames_h[pos] = sp["pixels"][off + t0_i][None].repeat(H_hist, axis=0)
                    acts_h[pos] = 0.0
                else:
                    frames_h[pos] = sp["pixels"][off + t0_i - (H_hist - 1) : off + t0_i + 1]
                    acts_h[pos] = sp["action"][off + t0_i - (H_hist - 1) : off + t0_i]
                frames_g[pos] = sp["pixels"][off + t0_i + gap]
                pos += 1

        with torch.no_grad():
            fh_t = torch.from_numpy(frames_h).to(device, non_blocking=True)
            fg_t = torch.from_numpy(frames_g).to(device, non_blocking=True)
            ah_t = torch.from_numpy(acts_h).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                p_hist = model.encoder(fh_t.reshape(pool_n * H_hist, 72, 72, 3)).reshape(pool_n, H_hist, N_TOK, -1).float()
                p_goal = model.encoder(fg_t).float()
                p0_all = p_hist[:, -1]
                vel0_all = p0_all - p_hist[:, -2]
                w_cur = model.controllability_mask(p0_all).float()
                w_g = model.controllability_mask(p_goal).float()

            w_ctrl_all = 0.5 * (0.5 * (w_cur + w_g) + torch.maximum(w_cur, w_g))
            w_ctrl_all = w_ctrl_all / w_ctrl_all.mean(dim=-1, keepdim=True).clamp_min(1e-4)

            # Unsupervised salience selection: within each level, keep 50% random + 50% highest spatial change spread
            # (naturally surfaces multi-entity box pushes & non-trivial maze traversals with ZERO labels!).
            delta_patch = (p_goal - p0_all).square().mean(dim=-1)  # [pool_n, 144]
            d_max = delta_patch.amax(dim=-1, keepdim=True).clamp_min(1e-4)
            change_area = (delta_patch > 0.25 * d_max).float().sum(dim=-1)
            sal_score = change_area * delta_patch.mean(dim=-1).sqrt()

            keep_idx_list = []
            for li in range(len(lvls)):
                s_i = li * (per_lvl * 2)
                e_i = s_i + per_lvl * 2
                n_top = per_lvl // 2
                n_rnd = per_lvl - n_top
                ord_l = torch.argsort(sal_score[s_i:e_i], descending=True)
                keep_idx_list.append(s_i + ord_l[:n_top])
                rest = ord_l[n_top:]
                perm = rest[torch.randperm(len(rest), device=device)[:n_rnd]]
                keep_idx_list.append(s_i + perm)
            keep_idx = torch.cat(keep_idx_list, dim=0)

            p_hist_k = p_hist[keep_idx]
            ah_k = ah_t[keep_idx]
            p0_k = p0_all[keep_idx]
            vel0_k = vel0_all[keep_idx]
            pg_k = p_goal[keep_idx]
            wc_k = w_ctrl_all[keep_idx]
            sal_k = sal_score[keep_idx]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h_ctx_k = model.encode_history(p_hist_k, ah_k).float()
                s1_k = model.sys1_modes(p0_k, pg_k, h_ctx_k).float()

            elites_k, best_cost_k = _latent_cem_teacher(
                model,
                p0_k,
                vel0_k,
                h_ctx_k,
                pg_k,
                wc_k,
                s1_k,
                base_dirs,
                horizon=H_roll,
                num_samples=cem_samples,
                n_steps=cem_iters,
            )

            # Weight plans that both meaningfully improve over start state AND cover broad multi-entity changes
            start_cost = ((p0_k - pg_k).square().mean(dim=-1) * wc_k).mean(dim=-1)
            improv = (start_cost - best_cost_k).clamp_min(0.0) / start_cost.clamp_min(1e-3)
            sal_w = (sal_k / sal_k.mean().clamp_min(1e-4)).clamp(0.7, 2.0)
            w_sample = (0.35 + 1.15 * improv.clamp(0.0, 1.0)) * sal_w

            buf_p0.append(p0_k.to(torch.bfloat16).cpu())
            buf_vel0.append(vel0_k.to(torch.bfloat16).cpu())
            buf_hctx.append(h_ctx_k.to(torch.bfloat16).cpu())
            buf_pg.append(pg_k.to(torch.bfloat16).cpu())
            buf_wc.append(wc_k.to(torch.float16).cpu())
            buf_elites.append(elites_k.to(torch.float16).cpu())
            buf_weights.append(w_sample.to(torch.float32).cpu())

        if bi == 1 or bi % 50 == 0 or bi == n_plan_batches:
            print(
                f"  [CEM-Teacher] batch {bi:4d}/{n_plan_batches} ({bi * actual_pb:,} plans, {(time.perf_counter()-t0)/60:.2f}m) "
                f"mean_improv={improv.mean().item():.3f} best_cost={best_cost_k.mean().item():.4f}",
                flush=True,
            )

    all_p0 = torch.cat(buf_p0, dim=0)
    all_vel0 = torch.cat(buf_vel0, dim=0)
    all_hctx = torch.cat(buf_hctx, dim=0)
    all_pg = torch.cat(buf_pg, dim=0)
    all_wc = torch.cat(buf_wc, dim=0)
    all_elites = torch.cat(buf_elites, dim=0)
    all_w = torch.cat(buf_weights, dim=0)
    n_buf = all_p0.shape[0]
    t_collect = time.perf_counter() - t0
    print(f"[Distill-Sys1] Collected {n_buf:,} imagined CEM plans in {t_collect/60:.2f}m. Starting System-1 distillation...", flush=True)

    # Phase 2: Distill into sys1_conv + sys1_head using BOTH CEM Expert Distillation + Imagination Gradient Backprop!
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    t_train0 = time.perf_counter()
    # Stronger temporal emphasis on immediate action step 0 & 1 (receding-horizon MPC executes step 0!)
    step_w = torch.tensor([2.6, 1.8, 1.3, 1.0, 0.85, 0.75, 0.65, 0.60], device=device, dtype=torch.float32)
    step_w = step_w / step_w.mean()

    model.sys1_conv.train()
    model.sys1_head.train()

    for step in range(1, train_steps + 1):
        warm = min(150, train_steps // 10)
        sc = (
            (step / max(1, warm))
            if step < warm
            else (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, train_steps - warm))))
        )
        for pg in opt.param_groups:
            pg["lr"] = lr * sc

        idx = torch.randint(0, n_buf, (train_batch,))
        p0_b = all_p0[idx].to(device, dtype=torch.float32, non_blocking=True)
        vel0_b = all_vel0[idx].to(device, dtype=torch.float32, non_blocking=True)
        hctx_b = all_hctx[idx].to(device, dtype=torch.float32, non_blocking=True)
        pg_b = all_pg[idx].to(device, dtype=torch.float32, non_blocking=True)
        wc_b = all_wc[idx].to(device, dtype=torch.float32, non_blocking=True)
        elites_b = all_elites[idx].to(device, dtype=torch.float32, non_blocking=True)  # [B, 8, 8, 2]
        w_b = all_w[idx].to(device, non_blocking=True)
        w_b = w_b / w_b.mean().clamp_min(1e-4)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            modes_pred = model.sys1_modes(p0_b, pg_b, hctx_b)  # [B, 8, 8, 2]

            # 1. Mode 0 = Exact Unimodal Best CEM Elite (heavily step-0 weighted for <10ms Direct MPC!)
            l_m0_seq = (F.smooth_l1_loss(modes_pred[:, 0], elites_b[:, 0], reduction="none", beta=0.12).mean(dim=-1) * step_w[None, :]).mean(dim=-1)
            l_m0 = (l_m0_seq * w_b).mean()

            # 2. Modes 1..7 = Multi-Modal Top-Elite Coverage (WTA against top-8 diverse CEM elites for FastGuard!)
            # Pairwise distance [B, 7_modes, 8_elites]
            m_div = modes_pred[:, 1:]  # [B, 7, 8, 2]
            pw = (
                F.smooth_l1_loss(
                    m_div[:, :, None].expand(-1, -1, 8, -1, -1),
                    elites_b[:, None].expand(-1, 7, -1, -1, -1),
                    reduction="none",
                    beta=0.15,
                ).mean(dim=-1)
                * step_w[None, None, None, :]
            ).mean(dim=-1)  # [B, 7, 8]
            # Every elite is covered by at least one mode + every mode matches a valid elite!
            l_wta = (0.55 * pw.amin(dim=1).mean(dim=-1) + 0.45 * pw.amin(dim=2).mean(dim=-1)) * w_b
            l_modes = l_wta.mean()

            # 3. Differentiable Imagination Backprop through FROZEN EntityFiber-JEPA v2 World Model!
            # Directly minimizes the exact CEM objective (`d_min + 0.30 * d_end + 0.25 * ep_u`) on Mode 0
            # AND randomly selected Mode k in 1..7 on a 64-sample sub-batch for fast throughput!
            im_n = min(64, train_batch)
            im_m, im_a, im_b = model.rollout_twin(p0_b[:im_n], vel0_b[:im_n], modes_pred[:im_n, 0], hctx_b[:im_n])
            dh = ((im_m.float() - pg_b[:im_n, None]).square().mean(dim=-1) * wc_b[:im_n, None]).mean(dim=-1)
            ep_u = (im_a.float() - im_b.float()).square().mean(dim=(-1, -2, -3))
            l_im0 = ((dh.amin(dim=-1) + 0.30 * dh[:, -1] + 0.25 * ep_u) * w_b[:im_n]).mean()

            loss = 2.0 * l_m0 + 1.0 * l_modes + 0.85 * l_im0

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite distillation loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
        opt.step()

        if step == 100 or step % 400 == 0 or step == train_steps:
            print(
                f"  [Distill-Sys1] step {step:4d}/{train_steps} ({(time.perf_counter()-t_train0)/60:.2f}m) "
                f"loss={loss.item():.4f} m0={l_m0.item():.4f} modes={l_modes.item():.4f} im={l_im0.item():.4f}",
                flush=True,
            )

    # Verify exact bit-for-bit preservation of all non-sys1 world-model weights!
    max_diff = 0.0
    for name, ref in frozen_snap.items():
        cur = dict(model.named_parameters())[name].detach().cpu()
        d = (cur - ref).abs().max().item()
        if d > max_diff:
            max_diff = d
    if max_diff != 0.0:
        raise RuntimeError(f"Frozen world-model weights mutated! max_abs_diff={max_diff}")

    return {
        "n_imagined_cem_plans": int(n_buf),
        "plan_collection_sec": round(t_collect, 2),
        "distill_train_sec": round(time.perf_counter() - t_train0, 2),
        "distill_steps": int(train_steps),
        "trainable_sys1_params": int(n_trainable),
        "frozen_world_model_params": int(n_frozen),
        "world_model_max_abs_diff": float(max_diff),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cleanjepa-root", type=Path, default=Path("/root/CleanJepa"))
    p.add_argument("--grid9-data", type=Path, default=Path("/root/CleanJepa/data_grid9"))
    p.add_argument("--base-ckpt", type=Path, default=Path("models/multimodal/fiber_v10_entity_v2_grid9_s42.pt"))
    p.add_argument("--out-ckpt", type=Path, default=Path("models/multimodal/fiber_v10_entity_v2_distilled_s42.pt"))
    p.add_argument("--report", type=Path, default=Path("results/multimodal/omni_v10/entity_v2_distilled_s42.json"))
    p.add_argument("--num-plans", type=int, default=18000)
    p.add_argument("--plan-batch", type=int, default=60)
    p.add_argument("--cem-samples", type=int, default=128)
    p.add_argument("--cem-iters", type=int, default=4)
    p.add_argument("--train-steps", type=int, default=3600)
    p.add_argument("--train-batch", type=int, default=192)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-cem-eval", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    device = torch.device(a.device)
    ck = torch.load(a.base_ckpt, map_location="cpu", weights_only=True)
    n_slots = int(ck.get("n_slots", 6))
    model = Grid9EntityFiberV2Model(dim=192, depth=6, heads=6, z_dim=32, n_modes=8, n_slots=n_slots).to(device)
    model.load_state_dict(ck["state"], strict=True)

    # Hash base checkpoint for provenance
    hb = hashlib.sha256()
    with a.base_ckpt.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            hb.update(ch)
    base_sha = hb.hexdigest()

    splits = _load_grid9_splits(a.grid9_data)
    distill_meta = distill_sys1_only(
        model,
        splits,
        device,
        num_plans=a.num_plans,
        plan_batch=a.plan_batch,
        cem_samples=a.cem_samples,
        cem_iters=a.cem_iters,
        train_steps=a.train_steps,
        train_batch=a.train_batch,
        lr=a.lr,
        seed=a.seed,
    )

    a.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "seed": a.seed,
            "n_slots": n_slots,
            "base_ckpt": str(a.base_ckpt),
            "base_sha256": base_sha,
            "distill_meta": distill_meta,
        },
        a.out_ckpt,
    )
    ho = hashlib.sha256()
    with a.out_ckpt.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            ho.update(ch)
    out_sha = ho.hexdigest()

    res_dir = evaluate_grid9_scratch_v5(model, a.cleanjepa_root, device, method="direct", seed=0)
    res_fg = evaluate_grid9_scratch_v5(model, a.cleanjepa_root, device, method="fast_guard", seed=0)
    res_cem = (
        None
        if a.skip_cem_eval
        else evaluate_grid9_scratch_v5(model, a.cleanjepa_root, device, method="cem", seed=0)
    )
    # Fresh unseen evaluation panel (seed=100, 100 tasks/level = 600 unseen tasks!) to rule out panel overfitting!
    res_dir_fresh = evaluate_grid9_scratch_v5(model, a.cleanjepa_root, device, method="direct", num_tasks=100, seed=100)
    res_fg_fresh = evaluate_grid9_scratch_v5(model, a.cleanjepa_root, device, method="fast_guard", num_tasks=100, seed=100)
    res_cem_fresh = (
        None
        if a.skip_cem_eval
        else evaluate_grid9_scratch_v5(model, a.cleanjepa_root, device, method="cem", num_tasks=100, seed=100)
    )

    report = {
        "model": a.out_ckpt.stem,
        "sha256": out_sha,
        "base_model": a.base_ckpt.stem,
        "base_sha256": base_sha,
        "seed": a.seed,
        "n_slots": n_slots,
        "from_scratch_zero_pretrained": True,
        "zero_pixel_decoder": True,
        "zero_object_labels": True,
        "zero_level_ids": True,
        "zero_simulator_distillation_queries": True,
        "trainable_params": sum(p.numel() for p in model.parameters()),
        "distillation": distill_meta,
        "entity_fiber_v2_distilled_direct": res_dir,
        "entity_fiber_v2_distilled_fast_guard": res_fg,
        "entity_fiber_v2_distilled_cem": res_cem,
        "fresh_panel_seed100_n600_direct": res_dir_fresh,
        "fresh_panel_seed100_n600_fast_guard": res_fg_fresh,
        "fresh_panel_seed100_n600_cem": res_cem_fresh,
        "published_cleanjepa_baselines": PUBLISHED_GRID9,
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")

    print("\n=== UPGRADE #4: IMAGINATION-DISTILLED ENTITYFIBER-JEPA v2 (100% FROM-SCRATCH!) ===", flush=True)
    rows = [
        ("Official Direct (<10ms)", res_dir),
        ("Official FastGuard", res_fg),
        ("Fresh-600 Direct (<10ms)", res_dir_fresh),
        ("Fresh-600 FastGuard", res_fg_fresh),
    ]
    if res_cem is not None:
        rows.append(("Official CEM (300 tasks)", res_cem))
    if res_cem_fresh is not None:
        rows.append(("Fresh-600 CEM (600 tasks)", res_cem_fresh))
    for lbl, r in rows:
        d = r["levels"]
        print(
            f"{lbl:26s} | L0={d['l0']['success_rate']:5.1f} L1={d['l1']['success_rate']:5.1f} "
            f"L2={d['l2']['success_rate']:5.1f} L3={d['l3']['success_rate']:5.1f} "
            f"L4={d['l4']['success_rate']:5.1f} L5={d['l5']['success_rate']:5.1f} | Mean={r['mean_success_rate']:6.2f}%",
            flush=True,
        )
    print(f"Saved {a.report} (sha={out_sha[:16]}, wm_max_diff={distill_meta['world_model_max_abs_diff']})", flush=True)


if __name__ == "__main__":
    main()
