"""Breakthrough #2: EntityFiber-JEPA (`12x12` 100% From-Scratch Pure-JEPA + Unsupervised Causal Entity-Slot Contact Graph).

Directly targets multi-body rigid-body contact reasoning (e.g., Grid9 L3 Push) with:
  - ZERO DINOv2 / pretrained weights
  - ZERO object labels or segmentation masks
  - ZERO pixel decoder
  - ZERO level IDs at train or test time!

Augments our 12x12 non-aliased `Grid9ScratchV4Model` with `CausalEntitySlotEncoder` (K=6 spatial entity slots
with differentiable 2D centroids) + `ContactImpulseInteractionLayer` (explicit proximity-gated pairwise impulse
message passing `exp(-alpha * d^2) * phi(s_i, s_j, dr_ij, dv_ij, act)` broadcast back into the patch fiber).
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

from fiberjepa import entity_slots

from .omni_v6_grid9 import LEVEL_FILES, PUBLISHED_GRID9, _load_grid9_splits
from .omni_v7_grid9_scratch_v4 import (
    N_TOK,
    Grid9ScratchV4Model,
    ScratchPureJEPAEncoder12,
    _spatial_diversity_loss,
)
from .omni_v7_grid9_scratch_v5 import evaluate_grid9_scratch_v5


class Grid9EntityFiberModel(Grid9ScratchV4Model):
    """100% From-Scratch 12x12 Pure-JEPA fused with Unsupervised Causal Entity-Slot Contact Graph!"""

    def __init__(self, dim: int = 192, depth: int = 6, heads: int = 6, z_dim: int = 32, n_modes: int = 8, n_slots: int = 6):
        super().__init__(dim=dim, depth=depth, heads=heads, z_dim=z_dim, n_modes=n_modes)
        self.n_slots = n_slots
        self.slot_enc = entity_slots.CausalEntitySlotEncoder(dim=dim, n_slots=n_slots, grid_h=12, grid_w=12, iters=2)
        self.contact_graph = entity_slots.ContactImpulseInteractionLayer(
            dim=dim, act_dim=2, ctx_dim=dim, n_slots=n_slots
        )

    def step_twin(
        self, p_cur: Tensor, p_vel: Tensor, act: Tensor, h_ctx: Tensor, z: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        b, _, d = p_cur.shape
        z_in = p_cur.new_zeros((b, self.z_dim)) if z is None else z.to(p_cur.dtype)
        cond = self.act_enc(torch.cat((act.to(p_cur.dtype), h_ctx.to(p_cur.dtype), z_in), dim=-1))
        x = p_cur + self.vel_proj(p_vel) + self.pos2d.to(p_cur.dtype)
        for blk in self.dyn_blocks:
            x = blk(x, cond)

        # Unsupervised Entity-Slot extraction & explicit pairwise contact impulse message passing!
        slots, centroids, attn = self.slot_enc(p_cur)
        slot_vel = torch.einsum("bkn,bnd->bkd", attn, p_vel.to(attn.dtype))
        dp_ea, dp_eb, _ = self.contact_graph(slots, slot_vel, centroids, attn, act, h_ctx)

        pa = F.layer_norm(p_cur + self.head_a(x) + dp_ea, (d,))
        pb = F.layer_norm(p_cur + self.head_b(x) + dp_eb, (d,))
        pm = F.layer_norm(0.5 * (pa + pb), (d,))
        return pm, pa, pb


def train_and_eval(a: argparse.Namespace) -> None:
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    model = Grid9EntityFiberModel(dim=192, depth=6, heads=6, z_dim=32, n_modes=8, n_slots=a.n_slots).to(device)
    if not a.eval_only:
        splits = _load_grid9_splits(a.grid9_data)
        ema_enc = ScratchPureJEPAEncoder12(dim=192).to(device)
        ema_enc.load_state_dict(model.encoder.state_dict())
        ema_enc.requires_grad_(False)

        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02)
        rng = np.random.default_rng(a.seed)
        lvls = tuple(LEVEL_FILES.keys())
        per_lvl = a.batch // len(lvls)
        b_tot = per_lvl * len(lvls)
        H_hist, H_roll = 4, 8
        t0 = time.perf_counter()
        print(
            f"Training 100% FROM-SCRATCH EntityFiber-JEPA (K={a.n_slots} causal contact slots, seed={a.seed}, "
            f"ZERO DINOv2 / Decoder / Object Labels / Level IDs!): {sum(p.numel() for p in model.parameters()):,} params, steps={a.steps}",
            flush=True,
        )

        for step in range(1, a.steps + 1):
            warm = min(300, a.steps // 10)
            sc = (step / max(1, warm)) if step < warm else (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm))))
            for pg in opt.param_groups:
                pg["lr"] = a.lr * sc

            frames = np.empty((b_tot, H_hist + H_roll, 72, 72, 3), dtype=np.uint8)
            acts = np.empty((b_tot, H_hist - 1 + H_roll, 2), dtype=np.float32)
            pos = 0
            for lvl in lvls:
                sp = splits[lvl]
                chosen = sp["train_eps"][rng.integers(0, len(sp["train_eps"]), size=per_lvl)]
                for ep_id in chosen:
                    off, L = int(sp["ep_off"][ep_id]), int(sp["ep_len"][ep_id])
                    t0_i = int(rng.integers(H_hist - 1, L - H_roll - 1))
                    frames[pos] = sp["pixels"][off + t0_i - (H_hist - 1) : off + t0_i + H_roll + 1]
                    acts[pos] = sp["action"][off + t0_i - (H_hist - 1) : off + t0_i + H_roll]
                    pos += 1

            fr_t = torch.from_numpy(frames).to(device, non_blocking=True)
            acts_t = torch.from_numpy(acts).to(device, non_blocking=True)
            n_all = H_hist + H_roll

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                p_all_on = model.encoder(fr_t.reshape(b_tot * n_all, 72, 72, 3)).reshape(b_tot, n_all, N_TOK, 192)
                p_hist, p_fut_on = p_all_on[:, :H_hist], p_all_on[:, H_hist:]
                with torch.no_grad():
                    p_all_ema = ema_enc(fr_t.reshape(b_tot * n_all, 72, 72, 3)).reshape(b_tot, n_all, N_TOK, 192)
                    p_seq_ema = p_all_ema[:, H_hist - 1 :]
                    p_fut_tgt = p_seq_ema[:, 1:]

                p0 = p_hist[:, -1]
                p_vel0 = p0 - p_hist[:, -2]
                a_hist, a_roll = acts_t[:, : H_hist - 1], acts_t[:, H_hist - 1 :]
                h_ctx = model.encode_history(p_hist, a_hist)

                # Unsupervised slot diversity & spatial separation (zero labels!)
                s0, c0, _ = model.slot_enc(p0)
                l_slot = entity_slots.slot_separation_loss(c0, min_dist=0.32) + 0.35 * model.sigreg(
                    s0.float().reshape(-1, 192)
                )

                dp_rms = (p_fut_on[:, 0] - p0).float().pow(2).mean(dim=-1).add(1e-6).sqrt().amax(dim=-1)
                l_sig_enc = model.sigreg(p0.float().reshape(-1, 192)[::8]) + _spatial_diversity_loss(p0) + F.relu(0.32 - dp_rms).mean()

                a1_hat = model.predict_inverse_action(p0, p_fut_on[:, 0], h_ctx, multi_step=False)
                a4_hat = model.predict_inverse_action(p0, p_fut_on[:, 3], h_ctx, multi_step=True)
                l_inv = F.smooth_l1_loss(a1_hat, a_roll[:, 0], beta=0.1) + F.smooth_l1_loss(a4_hat, a_roll[:, :4].mean(dim=1), beta=0.1)

                pr_m, pr_a, pr_b = model.rollout_twin(p0, p_vel0, a_roll, h_ctx)
                with torch.no_grad():
                    sh_m, _, _ = model.rollout_twin(p0, p_vel0, torch.roll(a_roll, 1, 0), h_ctx)
                    err_true = (pr_m.detach() - p_fut_tgt).square().mean(dim=-1)
                    err_shuf = (sh_m.detach() - p_fut_tgt).square().mean(dim=-1)
                    lev_raw = (err_shuf - err_true).clamp_min(0.0).amax(dim=1)
                    lev_norm = lev_raw / lev_raw.amax(dim=-1, keepdim=True).clamp_min(1e-3)

                    delta_far = (p_fut_tgt[:, -1] - p_seq_ema[:, 0]).square().mean(dim=-1)
                    delta_norm = delta_far / delta_far.amax(dim=-1, keepdim=True).clamp_min(1e-3)
                    change_area = (lev_norm > 0.25).float().sum(dim=-1)
                    multi_ent_w = (change_area / change_area.mean().clamp_min(1.0)).clamp(0.6, 2.5)
                    w_dyn = 0.20 + 3.2 * lev_norm + 2.8 * delta_norm

                m_a = (torch.rand((b_tot, 1, 1, 1), device=device) < 0.85).float()
                m_b = (torch.rand((b_tot, 1, 1, 1), device=device) < 0.85).float()
                ea = ((pr_a - p_fut_tgt).square().mean(-1) * w_dyn[:, None]).mean(-1)
                eb = ((pr_b - p_fut_tgt).square().mean(-1) * w_dyn[:, None]).mean(-1)
                l_dyn = (
                    (ea * m_a[:, :, 0, 0] * multi_ent_w[:, None]).mean()
                    + (eb * m_b[:, :, 0, 0] * multi_ent_w[:, None]).mean()
                    + (1.0 - F.cosine_similarity(pr_m, p_fut_tgt, dim=-1).mean())
                )

                w_sal = (0.18 + 0.82 * delta_norm).float()
                w_sal = w_sal / w_sal.mean(dim=-1, keepdim=True).clamp_min(1e-4)
                d_mat = ((pr_m.float()[:, :, None] - p_seq_ema.float()[:, None, :]).square().mean(-1) * w_sal[:, None, None, :]).mean(-1)
                d_mat_on = ((p_fut_on.float()[:, :, None] - p_seq_ema.float()[:, None, :]).square().mean(-1) * w_sal[:, None, None, :]).mean(-1)
                t_lbl = torch.arange(1, H_roll + 1, device=device)[None, :].expand(b_tot, H_roll)
                ce_pred = F.cross_entropy((-d_mat * 16.0).reshape(-1, H_roll + 1), t_lbl.reshape(-1), reduction="none").reshape(b_tot, H_roll).mean(-1)
                ce_on = F.cross_entropy((-d_mat_on * 16.0).reshape(-1, H_roll + 1), t_lbl.reshape(-1), reduction="none").reshape(b_tot, H_roll).mean(-1)
                l_temp_nce = 0.5 * ((ce_pred * multi_ent_w).mean() + (ce_on * multi_ent_w).mean())

                if step >= 150:
                    sh_m_g, _, _ = model.rollout_twin(p0, p_vel0, torch.roll(a_roll, 1, 0), h_ctx)
                    l_margin = F.relu(0.12 + (pr_m - p_fut_tgt).square().mean(dim=(-1, -2, -3)) - (sh_m_g - p_fut_tgt).square().mean(dim=(-1, -2, -3))).mean()
                else:
                    l_margin = l_dyn.new_zeros(())

                w_ctrl_hat = model.controllability_mask(p0.detach())
                l_ctrl = F.smooth_l1_loss(w_ctrl_hat, (0.02 + 0.98 * lev_norm).detach(), beta=0.1)

                z_post = model.encode_posterior(p0.detach(), p_fut_tgt[:, 0], a_roll[:, 0])
                pm_z, _, _ = model.step_twin(p0.detach(), p_vel0.detach(), a_roll[:, 0], h_ctx.detach(), z=z_post)
                pm_0, _, _ = model.step_twin(p0.detach(), p_vel0.detach(), a_roll[:, 0], h_ctx.detach(), z=torch.zeros_like(z_post))
                l_stoch = F.smooth_l1_loss(pm_z, p_fut_tgt[:, 0], beta=0.2) + 0.3 * F.mse_loss(pm_0, pr_m[:, 0].detach()) + 0.35 * model.sigreg(z_post)

                g_k = int(step % H_roll)
                modes_s1 = model.sys1_modes(p0.detach(), p_fut_tgt[:, g_k], h_ctx.detach())
                valid_m = (torch.arange(H_roll, device=device)[None, None, :] <= g_k).expand(b_tot, model.n_modes, H_roll).float()[:, :, :, None].expand_as(modes_s1)
                per_mode = (F.smooth_l1_loss(modes_s1, a_roll[:, None].expand_as(modes_s1), reduction="none", beta=0.15) * valid_m).sum(dim=(2, 3)) / valid_m.sum(dim=(2, 3)).clamp_min(1.0)
                l_s1_bc = 0.35 * per_mode[:, 0].mean() + 0.50 * per_mode.amin(dim=1).mean() + 0.15 * per_mode.mean()

                loss = (
                    2.5 * l_inv
                    + 2.0 * l_temp_nce
                    + 1.6 * l_dyn
                    + 1.5 * l_margin
                    + 0.4 * l_sig_enc
                    + 0.25 * l_slot
                    + 1.5 * l_ctrl
                    + 0.35 * l_stoch
                    + 0.8 * l_s1_bc
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tau = 0.990 + 0.008 * min(1.0, step / 2500.0)
            with torch.no_grad():
                for pe, po in zip(ema_enc.parameters(), model.encoder.parameters()):
                    pe.mul_(tau).add_(po, alpha=1.0 - tau)

            if step % 500 == 0 or step == 100 or step == a.steps:
                print(
                    f"[EntityFiber s{a.seed}] step {step:4d}/{a.steps} ({(time.perf_counter()-t0)/60:.1f}m) "
                    f"loss={loss.item():.4f} inv={l_inv.item():.4f} nce={l_temp_nce.item():.3f} dyn={l_dyn.item():.4f} slot={l_slot.item():.4f}",
                    flush=True,
                )

        a.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "seed": a.seed, "n_slots": a.n_slots}, a.out_ckpt)
    else:
        ck = torch.load(a.out_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state"], strict=True)

    h = hashlib.sha256()
    with a.out_ckpt.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    sha = h.hexdigest()

    res_dir = evaluate_grid9_scratch_v5(model, a.cleanjepa_root, device, method="direct", seed=0)
    res_fg = evaluate_grid9_scratch_v5(model, a.cleanjepa_root, device, method="fast_guard", seed=0)
    res_cem = evaluate_grid9_scratch_v5(model, a.cleanjepa_root, device, method="cem", seed=0)

    report = {
        "model": a.out_ckpt.stem,
        "sha256": sha,
        "seed": a.seed,
        "n_slots": a.n_slots,
        "from_scratch_zero_pretrained": True,
        "zero_pixel_decoder": True,
        "zero_object_labels": True,
        "zero_level_ids": True,
        "trainable_params": sum(p.numel() for p in model.parameters()),
        "entity_fiber_direct": res_dir,
        "entity_fiber_fast_guard": res_fg,
        "entity_fiber_cem": res_cem,
        "published_cleanjepa_baselines": PUBLISHED_GRID9,
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== 100% FROM-SCRATCH ENTITYFIBER-JEPA (K={a.n_slots}, SEED={a.seed}) ===", flush=True)
    for lbl, r in (("EntityFiber Direct", res_dir), ("EntityFiber FastGuard", res_fg), ("EntityFiber CEM", res_cem)):
        d = r["levels"]
        print(
            f"{lbl:24s} | L0={d['l0']['success_rate']:5.1f} L1={d['l1']['success_rate']:5.1f} "
            f"L2={d['l2']['success_rate']:5.1f} L3={d['l3']['success_rate']:5.1f} "
            f"L4={d['l4']['success_rate']:5.1f} L5={d['l5']['success_rate']:5.1f} | Mean={r['mean_success_rate']:6.2f}%",
            flush=True,
        )
    print(f"Saved {a.report} (sha={sha[:16]})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cleanjepa-root", type=Path, default=Path("/root/CleanJepa"))
    p.add_argument("--grid9-data", type=Path, default=Path("/root/CleanJepa/data_grid9"))
    p.add_argument("--out-ckpt", type=Path, default=Path("models/multimodal/fiber_v10_entity_grid9_s0.pt"))
    p.add_argument("--report", type=Path, default=Path("results/multimodal/omni_v10/entity_grid9_s0.json"))
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--n-slots", type=int, default=6)
    p.add_argument("--steps", type=int, default=5200)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train_and_eval(p.parse_args())


if __name__ == "__main__":
    main()
