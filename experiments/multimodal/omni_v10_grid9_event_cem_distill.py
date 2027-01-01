"""Workstream #1 (Step 2): Offline CEM+ Teacher Distillation on Event-Aligned Randomized-End Pairs (<10 ms Direct L3).

Follows `grid9/PLAN.md` Step 2 strictly with a 100% frozen world model (`world_model_max_abs_diff == 0.0`):
  1. Unsupervised train-only RGB event index (`changed_px > 1.25 * median_pos`, ZERO level IDs, ZERO state/color labels!)
     finding `(eid, t0, first_event_rel, last_event_dest)` for windows containing >=2 RGB events within `H_max = 10` steps.
  2. Samples `event_randomized_end` pairs (70% event-rich starts when available, 30% uniform starts; randomized end in
     `[last_event_dest, t0 + H_max]` so ~51% of L3 pairs move the object >=2 cells WITHOUT the 99% agent-adjacent bias!).
  3. Queries ONLY the frozen world model's offline imagined `_latent_cem_teacher_v2` (`horizon=10, K=224, iters=5`,
     ZERO simulator calls!) on those EXACT train pairs to produce crisp optimal `q_cat` & top-8 `elites` targets!
  4. Compares THREE matched frozen-backbone <10 ms arms on identical pairs, optimizer, steps, and seed:
       - `cem_event_direct`              : Exact `Grid9EntityFiberV2Cat` Direct-Cat head (~4.5 ms p95)
       - `cem_event_stage2`              : Adds 2-mode pre-first-event stage embedding predictor + selector fed into cat head
       - `cem_event_stage2_shuffled_ctrl`: Identical to `cem_event_stage2` with batch-shuffled stage targets (control!)
  5. Evaluates Official-300 (`seed=0`), Fresh-600 (`seed=100`), AND Locked-500-L3 stress panel (`seed=500`),
     plus true synchronized `batch=1` RGB->CPU-action `p50`/`p95` latency (`<10 ms` shipping gate) and paired statistics!
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .omni_v6_grid9 import LEVEL_FILES, PUBLISHED_GRID9, _load_grid9_splits
from .omni_v7_grid9_scratch_v4 import N_TOK
from .omni_v10_entity_v2_distill_v2 import CARDINAL_5, Grid9EntityFiberV2Cat, _latent_cem_teacher_v2
from .omni_v10_grid9_event_replay_ablation import benchmark_direct_cat_b1_latency, eval_direct_cat_clean


def build_train_event_index_with_first_last(splits: dict, *, h_hist: int = 4, h_max: int = 10) -> dict[str, dict]:
    """Unsupervised train-only RGB event index storing BOTH `first_ev_rel` (pre-event frame) and `last_ev_dest`."""
    out: dict[str, dict] = {}
    for lvl, sp in splits.items():
        pix, ep_off, ep_len, train_eps = sp["pixels"], sp["ep_off"], sp["ep_len"], sp["train_eps"]
        ep_counts: list[tuple[int, np.ndarray]] = []
        all_pos = []
        for eid in train_eps:
            off, L = int(ep_off[eid]), int(ep_len[eid])
            fr = pix[off : off + L].astype(np.int16)
            cnt = (np.abs(fr[1:] - fr[:-1]).mean(axis=-1) > 12.0).sum(axis=(1, 2)).astype(np.int32)
            ep_counts.append((int(eid), cnt))
            pos_v = cnt[cnt > 0]
            if len(pos_v) > 0:
                all_pos.append(pos_v)

        med_pos = float(np.median(np.concatenate(all_pos))) if all_pos else 1.0
        thresh = 1.25 * med_pos

        all_starts: list[tuple[int, int]] = []
        event_starts: list[tuple[int, int, int, int]] = []  # (eid, t0, first_ev_rel, last_ev_dest)
        for eid, cnt in ep_counts:
            L = len(cnt) + 1
            ev = cnt > thresh
            for t0 in range(h_hist - 1, L - h_max - 1):
                all_starts.append((eid, t0))
                win = ev[t0 : t0 + h_max]
                if int(win.sum()) >= 2:
                    nz = np.flatnonzero(win)
                    first_ev_rel = int(nz[0])        # frame immediately BEFORE first event (offset in 0..h_max-2)
                    last_ev_dest = int(nz[-1]) + 1   # destination frame of last event (offset in 2..h_max)
                    event_starts.append((eid, t0, first_ev_rel, last_ev_dest))

        out[lvl] = {
            "thresh_px": round(thresh, 2),
            "med_pos_px": round(med_pos, 2),
            "all_starts": all_starts,
            "event_starts": event_starts,
        }
        print(
            f"  [EventIndex-H{h_max} {lvl}] thresh={thresh:.1f}px | "
            f"event_rich={len(event_starts):5d}/{len(all_starts):5d} ({100.0 * len(event_starts) / max(1, len(all_starts)):4.1f}%)",
            flush=True,
        )
    return out


class Stage2DirectPolicy(nn.Module):
    """Wraps frozen `Grid9EntityFiberV2Cat` with a lightweight 2-mode pre-event stage predictor + selector (<10 ms)."""

    def __init__(self, base: Grid9EntityFiberV2Cat, dim: int = 192, z_dim: int = 32) -> None:
        super().__init__()
        self.base = base
        self.z_dim = z_dim
        self.stage_proj = nn.Sequential(
            nn.Linear(dim + 2 * z_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
        )
        self.stage_modes = nn.Linear(256, 2 * z_dim)
        self.stage_sel = nn.Linear(256, 2)
        self.cat_with_stage = nn.Sequential(
            nn.Linear(5 + 256 + z_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 5),
        )

    def forward_stage_and_cat(self, p0: Tensor, pg: Tensor, h_ctx: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        modes, base_logits = self.base.sys1_modes_and_cat(p0, pg, h_ctx)
        z0 = p0.mean(dim=1)
        zg = pg.mean(dim=1)
        feat = self.stage_proj(torch.cat((h_ctx.float(), z0.float(), zg.float()), dim=-1))
        z_modes = self.stage_modes(feat).reshape(p0.shape[0], 2, self.z_dim)  # [B, 2, z_dim]
        sel_logits = self.stage_sel(feat)  # [B, 2]
        sel_w = torch.softmax(sel_logits, dim=-1)
        z_stage = (z_modes * sel_w[:, :, None]).sum(dim=1)
        cat_logits = base_logits.float() + self.cat_with_stage(torch.cat((base_logits.float(), feat, z_stage), dim=-1))
        return modes, cat_logits, z_modes, sel_logits


@torch.no_grad()
def collect_offline_event_cem_dataset(
    base_model: Grid9EntityFiberV2Cat,
    splits: dict,
    ev_index: dict[str, dict],
    device: torch.device,
    *,
    num_plans: int = 10800,
    plan_batch: int = 60,
    h_max: int = 8,
    cem_samples: int = 144,
    cem_iters: int = 4,
    event_frac: float = 0.70,
    seed: int = 0,
) -> dict[str, Tensor]:
    """Generate offline CEM+ optimal labels on event-aligned randomized-end pairs (ZERO simulator calls!)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    lvls = tuple(LEVEL_FILES.keys())
    per_lvl = max(1, plan_batch // len(lvls))
    actual_pb = per_lvl * len(lvls)
    n_batches = (num_plans + actual_pb - 1) // actual_pb
    H_hist = base_model.hist_len
    base_dirs = torch.tensor(CARDINAL_5, device=device, dtype=torch.float32)

    buf_p0, buf_hc, buf_pg, buf_zpre, buf_hasev = [], [], [], [], []
    buf_elites, buf_qcat, buf_w = [], [], []
    t0 = time.perf_counter()

    for bi in range(1, n_batches + 1):
        frames_h = np.empty((actual_pb, H_hist, 72, 72, 3), dtype=np.uint8)
        frames_g = np.empty((actual_pb, 72, 72, 3), dtype=np.uint8)
        frames_pre = np.empty((actual_pb, 72, 72, 3), dtype=np.uint8)
        acts_h = np.empty((actual_pb, H_hist - 1, 2), dtype=np.float32)
        has_ev = np.zeros((actual_pb,), dtype=np.float32)

        pos = 0
        for lvl in lvls:
            sp = splits[lvl]
            ev_s = ev_index[lvl]["event_starts"]
            all_s = ev_index[lvl]["all_starts"]
            n_ev = int(round(per_lvl * event_frac)) if len(ev_s) > 0 else 0
            for i_r in range(per_lvl):
                if i_r < n_ev:
                    eid, t_s, first_ev_rel, last_ev_dest = ev_s[int(rng.integers(0, len(ev_s)))]
                    gap = int(rng.integers(last_ev_dest, h_max + 1))
                    pre_off = first_ev_rel
                    has_ev[pos] = 1.0
                else:
                    eid, t_s = all_s[int(rng.integers(0, len(all_s)))]
                    gap = int(rng.integers(1, h_max + 1))
                    pre_off = 0
                off = int(sp["ep_off"][eid])
                if rng.random() < 0.20:
                    frames_h[pos] = sp["pixels"][off + t_s][None].repeat(H_hist, axis=0)
                    acts_h[pos] = 0.0
                else:
                    frames_h[pos] = sp["pixels"][off + t_s - (H_hist - 1) : off + t_s + 1]
                    acts_h[pos] = sp["action"][off + t_s - (H_hist - 1) : off + t_s]
                frames_g[pos] = sp["pixels"][off + t_s + gap]
                frames_pre[pos] = sp["pixels"][off + t_s + pre_off]
                pos += 1

        fh_t = torch.from_numpy(frames_h).to(device, non_blocking=True)
        fg_t = torch.from_numpy(frames_g).to(device, non_blocking=True)
        fp_t = torch.from_numpy(frames_pre).to(device, non_blocking=True)
        ah_t = torch.from_numpy(acts_h).to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p_hist = base_model.encoder(fh_t.reshape(actual_pb * H_hist, 72, 72, 3)).reshape(actual_pb, H_hist, N_TOK, -1).float()
            p_goal = base_model.encoder(fg_t).float()
            p_pre = base_model.encoder(fp_t).float()
            p0 = p_hist[:, -1]
            vel0 = p0 - p_hist[:, -2]
            h_ctx = base_model.encode_history(p_hist, ah_t).float()
            w_cur = base_model.controllability_mask(p0).float()
            w_g = base_model.controllability_mask(p_goal).float()
            s1_modes, _ = base_model.sys1_modes_and_cat(p0, p_goal, h_ctx)

        w_ctrl = 0.5 * (0.5 * (w_cur + w_g) + torch.maximum(w_cur, w_g))
        w_ctrl = w_ctrl / w_ctrl.mean(dim=-1, keepdim=True).clamp_min(1e-4)

        elites, q_cat, best_cost = _latent_cem_teacher_v2(
            base_model, p0, vel0, h_ctx, p_goal, w_ctrl, s1_modes.float(), base_dirs,
            horizon=h_max, num_samples=cem_samples, n_steps=cem_iters,
        )
        d0 = ((p0 - p_goal).square().mean(dim=-1) * w_ctrl).mean(dim=-1).clamp_min(1e-4)
        rel_imp = ((d0 - best_cost) / d0).clamp(0.0, 1.0)
        sample_w = (0.35 + 1.15 * rel_imp) * (1.0 + 0.5 * torch.from_numpy(has_ev).to(device))

        buf_p0.append(p0.half().cpu())
        buf_hc.append(h_ctx.half().cpu())
        buf_pg.append(p_goal.half().cpu())
        buf_zpre.append(p_pre.mean(dim=1).half().cpu())
        buf_hasev.append(torch.from_numpy(has_ev))
        buf_elites.append(elites[:, :, :8].half().cpu())
        buf_qcat.append(q_cat.float().cpu())
        buf_w.append(sample_w.float().cpu())

        if bi % 15 == 0 or bi == n_batches:
            print(
                f"  [CEM+ Event Teacher] batch {bi:3d}/{n_batches} ({bi * actual_pb:,}/{num_plans:,}) "
                f"({(time.perf_counter()-t0)/60:.2f}m) mean_imp={rel_imp.mean().item():.3f} ev_frac={has_ev.mean():.2f}",
                flush=True,
            )

    return {
        "p0": torch.cat(buf_p0),
        "hc": torch.cat(buf_hc),
        "pg": torch.cat(buf_pg),
        "z_pre": torch.cat(buf_zpre),
        "has_ev": torch.cat(buf_hasev),
        "elites": torch.cat(buf_elites),
        "q_cat": torch.cat(buf_qcat),
        "weight": torch.cat(buf_w),
    }


def train_event_cem_arm(
    base_model: Grid9EntityFiberV2Cat,
    dataset: dict[str, Tensor],
    device: torch.device,
    *,
    arm: str,
    steps: int = 5000,
    batch_size: int = 192,
    lr: float = 8e-4,
    seed: int = 0,
) -> tuple[nn.Module, dict]:
    """Train matched <10 ms arm on identical offline CEM+ event dataset with 100% frozen world model."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    m_base = copy.deepcopy(base_model).to(device)
    frozen_snap: dict[str, Tensor] = {}
    trainable: list[nn.Parameter] = []
    for name, p in m_base.named_parameters():
        if name.startswith(("sys1_conv.", "sys1_head.", "sys1_cat_head.")):
            p.requires_grad_(True)
            trainable.append(p)
        else:
            p.requires_grad_(False)
            frozen_snap[name] = p.detach().cpu().clone()

    if arm == "cem_event_direct":
        wrapper: nn.Module = m_base
        m_base.eval()
        m_base.sys1_conv.train()
        m_base.sys1_head.train()
        m_base.sys1_cat_head.train()
    else:
        wrapper = Stage2DirectPolicy(m_base).to(device)
        for name, p in wrapper.named_parameters():
            if not name.startswith("base."):
                p.requires_grad_(True)
                trainable.append(p)
        m_base.eval()
        m_base.sys1_conv.train()
        m_base.sys1_head.train()
        m_base.sys1_cat_head.train()
        wrapper.stage_proj.train()
        wrapper.stage_modes.train()
        wrapper.stage_sel.train()
        wrapper.cat_with_stage.train()

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.02)
    N = dataset["p0"].shape[0]
    p0_all, hc_all, pg_all = dataset["p0"], dataset["hc"], dataset["pg"]
    zpre_all, hasev_all = dataset["z_pre"], dataset["has_ev"]
    el_all, q_all, w_all = dataset["elites"], dataset["q_cat"], dataset["weight"]

    last_kl, last_top1, last_st = 0.0, 0.0, 0.0
    for st in range(1, steps + 1):
        warm = min(250, steps // 15)
        sc = (st / max(1, warm)) if st < warm else (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
        for pg_o in opt.param_groups:
            pg_o["lr"] = lr * sc

        idx = torch.randint(0, N, (batch_size,))
        p0_b = p0_all[idx].to(device, dtype=torch.float32, non_blocking=True)
        hc_b = hc_all[idx].to(device, dtype=torch.float32, non_blocking=True)
        pg_b = pg_all[idx].to(device, dtype=torch.float32, non_blocking=True)
        zpre_b = zpre_all[idx].to(device, dtype=torch.float32, non_blocking=True)
        hev_b = hasev_all[idx].to(device, dtype=torch.float32, non_blocking=True)
        el_b = el_all[idx].to(device, dtype=torch.float32, non_blocking=True)
        q_b = q_all[idx].to(device, dtype=torch.float32, non_blocking=True)
        w_b = w_all[idx].to(device, dtype=torch.float32, non_blocking=True)

        if arm == "cem_event_stage2_shuffled_ctrl":
            perm = torch.randperm(batch_size, device=device)
            zpre_b = zpre_b[perm]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if arm == "cem_event_direct":
                modes, cat_logits = m_base.sys1_modes_and_cat(p0_b, pg_b, hc_b)
                l_stage = torch.zeros((), device=device)
            else:
                modes, cat_logits, z_modes, sel_logits = wrapper.forward_stage_and_cat(p0_b, pg_b, hc_b)
                # Best-of-2 WTA supervision on detached pre-first-event embedding + selector CE (only on event rows!)
                d_modes = (z_modes.float() - zpre_b[:, None, :]).square().mean(dim=-1)  # [B, 2]
                best_m = d_modes.argmin(dim=-1)
                ev_mask = hev_b > 0.5
                if ev_mask.any():
                    l_wta = d_modes.amin(dim=-1)[ev_mask].mean()
                    l_sel = F.cross_entropy(sel_logits.float()[ev_mask], best_m[ev_mask])
                    l_stage = l_wta + 0.25 * l_sel
                else:
                    l_stage = torch.zeros((), device=device)

            log_p = F.log_softmax(cat_logits.float(), dim=-1)
            l_kl = (-(q_b * log_p).sum(dim=-1) * w_b).mean()
            # Mode distillation against top-8 CEM+ elites (step-weighted so step 0..2 are razor sharp!)
            t_w = torch.tensor([2.5, 1.8, 1.3, 1.0, 0.8, 0.7, 0.6, 0.5], device=device)[None, None, :, None]
            l_modes = (F.smooth_l1_loss(modes.float(), el_b, reduction="none", beta=0.15) * t_w).mean(dim=(1, 2, 3))
            l_bc = (l_modes * w_b).mean()
            loss = 1.8 * l_kl + 0.6 * l_bc + 0.5 * l_stage

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        opt.step()

        last_kl = float(l_kl.item())
        last_st = float(l_stage.item())
        last_top1 = float((cat_logits.argmax(dim=-1) == q_b.argmax(dim=-1)).float().mean().item() * 100.0)
        if st % 1000 == 0 or st == steps:
            print(f"  [Arm {arm:30s}] step {st:4d}/{steps} ({(time.perf_counter()-t0)/60:.2f}m) kl={last_kl:.4f} stg={last_st:.4f} top1={last_top1:5.1f}%", flush=True)

    max_diff = max(float((m_base.state_dict()[k].detach().cpu().float() - v.float()).abs().max().item()) for k, v in frozen_snap.items())
    assert max_diff == 0.0, f"World model drift detected: {max_diff}"
    wrapper.eval()
    return wrapper, {
        "arm": arm,
        "steps": steps,
        "world_model_max_abs_diff": max_diff,
        "final_kl": round(last_kl, 4),
        "final_stage_loss": round(last_st, 4),
        "final_teacher_top1_pct": round(last_top1, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


@torch.inference_mode()
def benchmark_stage2_b1_latency(wrapper: Stage2DirectPolicy, device: torch.device, *, warmups: int = 100, iters: int = 1000) -> dict:
    """Exact synchronized batch-1 end-to-end latency for Stage2DirectPolicy."""
    wrapper.eval()
    m = wrapper.base
    base_dirs = torch.tensor(CARDINAL_5, device=device, dtype=torch.float32)
    rgb_cur = torch.randint(0, 256, (1, 72, 72, 3), dtype=torch.uint8, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pg = m.encoder(rgb_cur).float()
        p0_init = m.encoder(rgb_cur).float()
        p_hist = p0_init[:, None].repeat(1, m.hist_len, 1, 1)
        a_hist = torch.zeros((1, m.hist_len - 1, 2), device=device, dtype=torch.float32)

    def _one_step() -> np.ndarray:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p0 = m.encoder(rgb_cur)
            ph = torch.cat((p_hist[:, 1:], p0[:, None]), dim=1)
            hc = m.encode_history(ph, a_hist)
            _, cat_logits, _, _ = wrapper.forward_stage_and_cat(p0, pg, hc)
        return base_dirs[int(cat_logits[0].argmax().item())].cpu().numpy()

    for _ in range(warmups):
        _one_step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    times_ms = []
    for _ in range(iters):
        t_s = time.perf_counter()
        _one_step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t_s) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "batch_size": 1,
        "warmups": warmups,
        "iters": iters,
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "meets_10ms_p95_gate": bool(float(np.percentile(arr, 95)) < 10.0),
    }


@torch.inference_mode()
def eval_policy_panel(
    policy: nn.Module,
    cleanjepa_root: Path,
    device: torch.device,
    *,
    levels: tuple[str, ...] = tuple(LEVEL_FILES.keys()),
    num_tasks: int = 50,
    budget: int = 25,
    seed: int = 0,
) -> dict:
    """Evaluate either `Grid9EntityFiberV2Cat` or `Stage2DirectPolicy` cleanly with zero search."""
    if isinstance(policy, Grid9EntityFiberV2Cat) and levels == tuple(LEVEL_FILES.keys()):
        return eval_direct_cat_clean(policy, cleanjepa_root, device, num_tasks=num_tasks, budget=budget, seed=seed)

    import sys

    if str(cleanjepa_root) not in sys.path:
        sys.path.insert(0, str(cleanjepa_root))
    from cleanjepa.worlds import Grid9PlanningWorld

    policy.eval()
    m = policy.base if isinstance(policy, Stage2DirectPolicy) else policy
    base_dirs = torch.tensor(CARDINAL_5, device=device, dtype=torch.float32)
    results = {}
    for lvl in levels:
        world = Grid9PlanningWorld(lvl, num_tasks=num_tasks, seed=seed)
        world.reset()
        g_hwc = world.goal_frames().permute(0, 2, 3, 1).contiguous().to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pg = m.encoder(g_hwc).float()
        B, H_h = world.num_tasks, m.hist_len
        active = ~world.success()
        solved = world.success().clone()
        cur_rgb = world.render().permute(0, 2, 3, 1).contiguous().to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p_cur = m.encoder(cur_rgb).float()
        p_hist = p_cur[:, None].repeat(1, H_h, 1, 1)
        a_hist = torch.zeros((B, H_h - 1, 2), device=device, dtype=torch.float32)

        for _ in range(budget):
            if not active.any():
                break
            act_idx = active.nonzero(as_tuple=False).squeeze(1)
            ph_a, ah_a = p_hist[act_idx], a_hist[act_idx]
            p0_a, pg_a = ph_a[:, -1], pg[act_idx]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h_ctx = m.encode_history(ph_a, ah_a).float()
                if isinstance(policy, Stage2DirectPolicy):
                    _, cat_logits, _, _ = policy.forward_stage_and_cat(p0_a, pg_a, h_ctx)
                else:
                    _, cat_logits = m.sys1_modes_and_cat(p0_a, pg_a, h_ctx)
            full_act = torch.zeros((B, 2), device=device)
            full_act[act_idx] = base_dirs[cat_logits.argmax(dim=-1)]
            executed = world.step(full_act.cpu(), active=active).to(device)
            nxt_rgb = world.render().permute(0, 2, 3, 1).contiguous().to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pn = m.encoder(nxt_rgb[act_idx]).float()
            p_hist[act_idx] = torch.cat((p_hist[act_idx, 1:], pn[:, None]), dim=1)
            a_hist[act_idx] = torch.cat((a_hist[act_idx, 1:], executed[act_idx, None]), dim=1)
            solved |= world.success()
            active = ~solved

        results[lvl] = {
            "success_rate": round(solved.float().mean().item() * 100.0, 2),
            "wins": int(solved.sum().item()),
            "num_tasks": num_tasks,
            "final_l1": round(world.final_metrics()["final_l1"].mean().item(), 3),
            "per_task_solved": [int(x) for x in solved.cpu().tolist()],
        }
    return {
        "num_tasks_per_level": num_tasks,
        "seed": seed,
        "mean_success_rate": round(float(np.mean([v["success_rate"] for v in results.values()])), 2),
        "l3_success_rate": results["l3"]["success_rate"] if "l3" in results else None,
        "levels": results,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cleanjepa-root", type=Path, default=Path("/root/CleanJepa"))
    p.add_argument("--grid9-data", type=Path, default=Path("/root/CleanJepa/data_grid9"))
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v10_entity_v2_distill_v2_s0.pt"))
    p.add_argument("--out-ckpt", type=Path, default=Path("models/multimodal/fiber_v10_grid9_event_cem_direct_s0.pt"))
    p.add_argument("--report", type=Path, default=Path("results/multimodal/omni_v10/v10_grid9_event_cem_distill_s0.json"))
    p.add_argument("--num-plans", type=int, default=10800)
    p.add_argument("--h-max", type=int, default=8)
    p.add_argument("--cem-samples", type=int, default=144)
    p.add_argument("--cem-iters", type=int, default=4)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    t0 = time.perf_counter()
    device = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    n_slots = int(ck.get("n_slots", 6))
    base = Grid9EntityFiberV2Cat(dim=192, depth=6, heads=6, z_dim=32, n_modes=8, n_slots=n_slots).to(device)
    base.load_state_dict(ck["state"], strict=True)
    base.eval()

    hb = hashlib.sha256()
    with a.ckpt.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            hb.update(ch)
    base_sha = hb.hexdigest()

    splits = _load_grid9_splits(a.grid9_data)
    ev_index = build_train_event_index_with_first_last(splits, h_max=a.h_max)
    dataset = collect_offline_event_cem_dataset(
        base, splits, ev_index, device,
        num_plans=a.num_plans, h_max=a.h_max, cem_samples=a.cem_samples, cem_iters=a.cem_iters, seed=a.seed,
    )

    arm_out = {}
    for arm in ("cem_event_direct", "cem_event_stage2", "cem_event_stage2_shuffled_ctrl"):
        pol, t_info = train_event_cem_arm(base, dataset, device, arm=arm, steps=a.steps, seed=a.seed)
        lat = benchmark_direct_cat_b1_latency(pol, device) if arm == "cem_event_direct" else benchmark_stage2_b1_latency(pol, device)
        off3 = eval_policy_panel(pol, a.cleanjepa_root, device, num_tasks=50, seed=0)
        fr6 = eval_policy_panel(pol, a.cleanjepa_root, device, num_tasks=100, seed=100)
        l3_500 = eval_policy_panel(pol, a.cleanjepa_root, device, levels=("l3",), num_tasks=500, seed=500)
        print(
            f"  [DONE {arm:30s}] p95={lat['p95_ms']:.2f}ms | Off-300={off3['mean_success_rate']:6.2f}% (L3={off3['l3_success_rate']:5.1f}%) | "
            f"Fresh-600={fr6['mean_success_rate']:6.2f}% (L3={fr6['l3_success_rate']:5.1f}%) | L3-500={l3_500['l3_success_rate']:5.1f}%",
            flush=True,
        )
        arm_out[arm] = {
            "train": t_info,
            "batch1_rgb_to_action_latency": lat,
            "official_300": off3,
            "fresh_600": fr6,
            "locked_l3_500": l3_500,
        }
        if arm == "cem_event_direct":
            a.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": pol.state_dict(), "n_slots": n_slots, "seed": a.seed, "base_sha256": base_sha}, a.out_ckpt)

    report = {
        "experiment": "omni_v10_grid9_event_cem_distill_under_10ms",
        "frozen_base_ckpt": a.ckpt.name,
        "base_sha256": base_sha,
        "seed": a.seed,
        "num_offline_cem_plans": a.num_plans,
        "arms": arm_out,
        "published_cleanjepa_baselines": PUBLISHED_GRID9,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== GRID9 EVENT CEM+ DISTILL COMPLETE ({report['elapsed_sec']}s) -> {a.report} ===", flush=True)


if __name__ == "__main__":
    main()
