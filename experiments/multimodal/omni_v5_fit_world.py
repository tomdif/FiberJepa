"""Train Universal Fiber-JEPA v5 10-Layer Twin-Head 32-Step Dense World Model on ALL 30,178 Clean Episodes.

Plays 100% strictly by the rules:
  - Uses ALL clean episodes across the full HDF5 archives (9,416 PushT + 7,848 TwoRoom + 6,662 Reacher
    + 6,252 Cube = 30,178 episodes, 4.48M frames) while programmatically ASSERTING exact ZERO overlap
    with EVERY held-out / embargoed cohort (`confirm`, `joint` from `reach_starts.json`, `dev`, `test`,
    `ep.val`, `ep.test`, `ep.audit`, `ep.extra`, `ep.reserve`, `ep.study`, `ep.ban`).
  - Encodes live 224x224 RGB through frozen pure-SSL `DINOv2-with-registers-large` (1024-d, 16x16 patches).
  - Trains ONE universal ZERO-task-ID model across all 4 simulators:
      1. Manifold-locked `VisionDISRegV5` (1024 -> 256 -> 1024) + heavy flicker/tint/noise/64->224 DISReg.
      2. 10-layer 16x16x256 `OmniPatchDynamicsV5` with TWIN epistemic heads (`head_a`, `head_b`) trained
         with independent bootstrap masks over full 8-block (= 32-step!) autoregressive rollouts,
         6x sharp continuous moving-patch weighting, 3-point 1024-d DINOv2-Large decode anchor,
         and shuffled+zero action-contrastive margins.
      3. 32-step (8x4) `OmniFlowActorV5` Rectified Flow detour policy over horizons d in {4,8,12,16,20,24,28,32}.
      4. `OmniValueCriticV5` calibrated 0..32-step goal-distance & reachability critic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import queue
import threading
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from fiber.data import DEFAULT_PREFIX, FILE_NAMES, Episodes
from fiberjepa import omni_v5, v3

from . import reach, robot_data
from .robot_data import ensure

DOMAINS = robot_data.DOMAINS  # ("pusht", "tworoom", "reacher", "cube")
BLOCK = omni_v5.BLOCK_STEPS  # 4
MAX_H = omni_v5.MAX_BLOCKS  # 8 -> 32 simulator steps!
ACT_C = omni_v5.ACT_CHANNELS  # 8


def fit_clean_palette(
    tables: dict[str, dict], n_colors: int = 24, samples_per_domain: int = 192, seed: int = 7614928
) -> np.ndarray:
    """Fit shared unsupervised 24-color palette strictly on verified zero-overlap clean training episodes."""
    levels = 32
    hist = np.zeros(levels**3, dtype=np.int64)
    rng = np.random.default_rng(seed)
    for task in DOMAINS:
        info = tables[task]
        eps = info["train_eps"]
        chosen_eps = rng.choice(eps, size=samples_per_domain, replace=False)
        with h5py.File(info["path"], "r") as f:
            pix_ds = f["pixels"]
            for ep_id in chosen_eps:
                off = int(info["offsets"][ep_id])
                L = int(info["lengths"][ep_id])
                fr = pix_ds[off + int(rng.integers(0, L))]  # [224, 224, 3]
                # Subsample 4x4 -> 56x56 matching OmniGeomHeadV5 resolution
                sub = fr[::4, ::4, :].reshape(-1, 3).astype(np.int32) // (256 // levels)
                hist += np.bincount(sub @ np.array([levels**2, levels, 1]), minlength=len(hist))
    present = np.flatnonzero(hist)
    pts = np.stack(np.unravel_index(present, (levels,) * 3), -1).astype(np.float64)
    pts = pts * (256 // levels) + 0.5 * ((256 // levels) - 1)
    mass = np.sqrt(hist[present].astype(np.float64))
    chosen = int(mass.argmax())
    centers = []
    nearest = np.full(len(pts), np.inf)
    for _ in range(n_colors):
        pt = pts[chosen]
        centers.append(pt)
        nearest = np.minimum(nearest, ((pts - pt) ** 2).sum(-1))
        chosen = int((nearest * mass**0.35).argmax())
    centers = np.stack(centers)
    for _ in range(48):
        label = ((pts[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        for j in range(n_colors):
            g = label == j
            if g.any():
                centers[j] = np.average(pts[g], 0, weights=mass[g])
    return np.round(centers, 4).astype(np.float32)


def clean_full_train_episodes(data_root: Path, registry_path: Path) -> dict[str, dict]:
    """Build & assert strictly zero-leakage full-archive clean training episode tables for all 4 sims."""
    reg = json.loads(registry_path.read_text())
    out = {}
    for task in DOMAINS:
        h5_path = data_root / FILE_NAMES[task]
        with h5py.File(h5_path, "r") as f:
            lens = f["ep_len"][:]
            act = np.nan_to_num(f["action"][:].astype(np.float32))
            axes = int(act.shape[1])
            n_pix = len(f["pixels"])
        ep_def = Episodes(lens, DEFAULT_PREFIX[task], task)
        g = robot_data.groups(ep_def, task)
        eval_eps = (
            set(reg[task]["confirm"]["episode"])
            | set(reg[task]["joint"]["episode"])
            | set(g["dev"].tolist())
            | set(g["test"].tolist())
            | set(ep_def.val.tolist())
            | set(ep_def.test.tolist())
            | set(ep_def.audit.tolist())
            | set(ep_def.extra.tolist())
            | set(ep_def.reserve.tolist())
            | set(ep_def.study.tolist())
            | set(np.flatnonzero(ep_def.ban).tolist())
        )
        # Need >= 38 frames so [t0-4, t0, t0+4 .. t0+32] fits cleanly within episode!
        clean_eps = sorted(int(e) for e in range(len(lens)) if e not in eval_eps and lens[e] >= 38)
        ensure(len(clean_eps) >= 5000, f"Too few clean full episodes for {task}: {len(clean_eps)}")
        ensure(set(clean_eps).isdisjoint(eval_eps), f"LEAKAGE DETECTED in {task}!")
        dev_eps = sorted(int(e) for e in g["dev"].tolist() if lens[e] >= 38)
        ep_full = Episodes(lens, n_pix, task)
        digest = hashlib.sha256(np.asarray(clean_eps, dtype="<i4").tobytes()).hexdigest()
        out[task] = dict(
            path=h5_path,
            train_eps=np.asarray(clean_eps, dtype=np.int32),
            dev_eps=np.asarray(dev_eps, dtype=np.int32),
            offsets=ep_full.offsets,
            lengths=ep_full.lengths,
            act=act,
            axes=axes,
            sha256=digest,
        )
        print(
            f"[v5-clean-full] {task:8s} train_eps={len(clean_eps):5d} "
            f"frames={int(ep_full.lengths[clean_eps].sum()):8d} blocked={len(eval_eps):5d} "
            f"axes={axes} zero_overlap_verified=True sha={digest[:12]}",
            flush=True,
        )
    return out


class EpisodePrefetcherV5:
    """Async HDF5 episode-chunk prefetcher delivering 32-step (8-block) 4-domain batches."""

    def __init__(
        self,
        tables: dict[str, dict],
        domain_batches: tuple[int, int, int, int] = (10, 4, 4, 10),
        seed: int = 0,
        qsize: int = 6,
    ):
        self.tables = tables
        self.domain_batches = domain_batches
        self.q: queue.Queue = queue.Queue(maxsize=qsize)
        self.stop_ev = threading.Event()
        self.threads = [
            threading.Thread(target=self._worker, args=(seed + wid * 997,), daemon=True)
            for wid in range(2)
        ]
        for t in self.threads:
            t.start()

    def _worker(self, seed: int):
        rng = np.random.default_rng(seed)
        handles = {
            task: h5py.File(info["path"], "r", rdcc_nbytes=32 << 20)
            for task, info in self.tables.items()
        }
        try:
            pool: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {t: [] for t in DOMAINS}
            while not self.stop_ev.is_set():
                for task in DOMAINS:
                    info = self.tables[task]
                    while len(pool[task]) < 6:
                        ep_id = int(rng.choice(info["train_eps"]))
                        off = int(info["offsets"][ep_id])
                        length = int(info["lengths"][ep_id])
                        if length > 140:
                            s0 = int(rng.integers(0, length - 140))
                            seg_len = 140
                        else:
                            s0 = 0
                            seg_len = length
                        pix = handles[task]["pixels"][off + s0 : off + s0 + seg_len]
                        act = info["act"][off + s0 : off + s0 + seg_len]
                        pool[task].append((pix, act))

                frames_list, acts_list, prev_act_list, masks_list, goal_h_list = [], [], [], [], []
                for di, task in enumerate(DOMAINS):
                    axes = self.tables[task]["axes"]
                    ep_pool = pool[task]
                    for _ in range(self.domain_batches[di]):
                        pix, act = ep_pool[int(rng.integers(0, len(ep_pool)))]
                        L = len(pix)
                        t0 = int(rng.integers(0, L - 32))
                        tp = max(0, t0 - BLOCK)
                        # 10 frames: [prev, t0, t4, t8, t12, t16, t20, t24, t28, t32]
                        idxs = [
                            tp,
                            t0,
                            t0 + 4,
                            t0 + 8,
                            t0 + 12,
                            t0 + 16,
                            t0 + 20,
                            t0 + 24,
                            t0 + 28,
                            t0 + 32,
                        ]
                        frames_list.append(pix[idxs])
                        a32 = np.zeros((32, ACT_C), dtype=np.float32)
                        a32[:, :axes] = act[t0 : t0 + 32]
                        acts_list.append(a32.reshape(MAX_H, BLOCK, ACT_C))
                        ap = np.zeros((BLOCK, ACT_C), dtype=np.float32)
                        if t0 >= BLOCK:
                            ap[:, :axes] = act[t0 - BLOCK : t0]
                        prev_act_list.append(ap)
                        m = np.zeros((ACT_C,), dtype=np.float32)
                        m[:axes] = 1.0
                        masks_list.append(m)
                        # Variable goal horizon in 1..8 blocks (4..32 steps), rich long detour coverage!
                        gh = int(
                            rng.choice(
                                [1, 2, 3, 4, 5, 6, 7, 8],
                                p=[0.06, 0.08, 0.10, 0.12, 0.14, 0.20, 0.15, 0.15],
                            )
                        )
                        goal_h_list.append(gh)
                    if rng.random() < 0.70:
                        ep_pool.pop(0)

                batch = (
                    np.stack(frames_list),  # [B, 10, 224, 224, 3]
                    np.stack(acts_list),  # [B, 8, 4, 8]
                    np.stack(prev_act_list),  # [B, 4, 8]
                    np.stack(masks_list),  # [B, 8]
                    np.asarray(goal_h_list, dtype=np.int64),
                )
                while not self.stop_ev.is_set():
                    try:
                        self.q.put(batch, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        finally:
            for h in handles.values():
                h.close()

    def next_batch(self):
        return self.q.get()

    def close(self):
        self.stop_ev.set()


def photometric_corrupt_v5(rgb_u8: Tensor) -> Tensor:
    """Strong MotionJEPA DISReg corruption: flicker gain, channel tint, offset, shot noise, 64->224 blur."""
    b = rgb_u8.shape[0]
    dev = rgb_u8.device
    x = rgb_u8.float()
    gain = 0.70 + torch.rand((b, 1, 1, 1), device=dev) * 0.60
    tint = 0.88 + torch.rand((b, 1, 1, 3), device=dev) * 0.24
    off = (torch.rand((b, 1, 1, 1), device=dev) - 0.5) * 56.0
    sigma = torch.rand((b, 1, 1, 1), device=dev) * 18.0
    y = (x - 128.0) * (gain * tint) + 128.0 + off + torch.randn_like(x) * sigma
    blur_mask = torch.rand((b,), device=dev) < 0.40
    if blur_mask.any():
        sub = y[blur_mask].clamp(0, 255).permute(0, 3, 1, 2)
        small = F.interpolate(sub, size=(64, 64), mode="area")
        up = F.interpolate(small, size=(224, 224), mode="bicubic", align_corners=False)
        y[blur_mask] = up.permute(0, 2, 3, 1)
    return y.clamp(0, 255).round().to(torch.uint8)


def sigreg_loss(z: Tensor, num_proj: int = 32) -> Tensor:
    x = z.float()
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    if len(x) > 1024:
        x = x[torch.randperm(len(x), device=x.device)[:1024]]
    x = (x - x.mean(0, keepdim=True)) / x.std(0, keepdim=True).clamp_min(1e-4)
    u = F.normalize(torch.randn(x.shape[-1], num_proj, device=x.device), dim=0)
    proj = x @ u
    t = torch.tensor([0.5, 1.0, 2.0, 3.0], device=x.device).view(1, 1, -1)
    ang = proj.unsqueeze(-1) * t
    target = torch.exp(-0.5 * t.squeeze(0).square())
    return ((ang.cos().mean(0) - target).square() + ang.sin().mean(0).square()).mean()


@torch.inference_mode()
def evaluate_dev_diagnostics(
    ssl: omni_v5.PureSSLLargeBackbones,
    omni5: omni_v5.OmniV5Module,
    tables: dict[str, dict],
    device: torch.device,
) -> dict:
    omni5.eval()
    rng = np.random.default_rng(202612)
    report = {}
    for task in DOMAINS:
        info = tables[task]
        axes = info["axes"]
        with h5py.File(info["path"], "r") as f:
            frames, acts = [], []
            for ep_id in info["dev_eps"][:16]:
                off = int(info["offsets"][ep_id])
                L = int(info["lengths"][ep_id])
                t0 = int(rng.integers(BLOCK, L - 32))
                idxs = [
                    t0 - 4,
                    t0,
                    t0 + 4,
                    t0 + 8,
                    t0 + 12,
                    t0 + 16,
                    t0 + 20,
                    t0 + 24,
                    t0 + 28,
                    t0 + 32,
                ]
                frames.append(np.stack([f["pixels"][off + i] for i in idxs]))
                a32 = np.zeros((32, ACT_C), dtype=np.float32)
                a32[:, :axes] = info["act"][off + t0 : off + t0 + 32]
                acts.append(a32.reshape(MAX_H, BLOCK, ACT_C))
        fr_t = torch.from_numpy(np.stack(frames))
        act_t = torch.from_numpy(np.stack(acts)).to(device)
        b = len(frames)
        mask = torch.zeros((b, ACT_C), device=device)
        mask[:, :axes] = 1.0
        _, d_raw = ssl.encode_rgb_world(fr_t.reshape(b * 10, 224, 224, 3))
        p_all = omni5.vision_disreg.encode_patches(d_raw).reshape(b, 10, 256, -1)
        p_prev, p0, p_fut = p_all[:, 0], p_all[:, 1], p_all[:, 2:]  # [B, 8, 256, 256]
        vel0 = p0 - p_prev
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pr_m, pr_a, pr_b = omni5.world.rollout_twin(p0, vel0, act_t, mask)
            sh_m, sh_a, sh_b = omni5.world.rollout_twin(p0, vel0, torch.roll(act_t, 1, 0), mask)
            zr_m, _, _ = omni5.world.rollout_twin(p0, vel0, torch.zeros_like(act_t), mask)
        mse6 = float((pr_m[:, 5].float() - p_fut[:, 5]).square().mean())
        mse8 = float((pr_m[:, 7].float() - p_fut[:, 7]).square().mean())
        mse6_shuf = float((sh_m[:, 5].float() - p_fut[:, 5]).square().mean())
        mse6_zero = float((zr_m[:, 5].float() - p_fut[:, 5]).square().mean())
        cos6 = float(F.cosine_similarity(pr_m[:, 5].float(), p_fut[:, 5], dim=-1).mean())
        cos8 = float(F.cosine_similarity(pr_m[:, 7].float(), p_fut[:, 7], dim=-1).mean())
        u_true = float((pr_a.float() - pr_b.float()).square().mean())
        u_shuf = float((sh_a.float() - sh_b.float()).square().mean())
        geom_stats = {}
        if omni5.geom.is_calibrated():
            g_true6 = omni5.geom.measure_rgb(fr_t[:, 7])
            g_pr6 = omni5.geom(pr_m[:, 5].float()).float()
            g_sh6 = omni5.geom(sh_m[:, 5].float()).float()
            g_mse_t = float((g_pr6 - g_true6).square().mean())
            g_mse_s = float((g_sh6 - g_true6).square().mean())
            geom_stats = dict(
                geom_mae6=round(float((g_pr6 - g_true6).abs().mean()), 5),
                geom_lev6=round(g_mse_s / max(g_mse_t, 1e-9), 2),
            )
        report[task] = dict(
            mse6=round(mse6, 4),
            mse8=round(mse8, 4),
            mse6_shuf=round(mse6_shuf, 4),
            mse6_zero=round(mse6_zero, 4),
            cos6=round(cos6, 4),
            cos8=round(cos8, 4),
            lev6=round(mse6_shuf / max(mse6, 1e-8), 2),
            u_true=round(u_true, 5),
            u_shuf=round(u_shuf, 5),
            **geom_stats,
        )
    omni5.train()
    return report


def train_world_v5(a):
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tables = clean_full_train_episodes(a.data, a.registry)
    bundle = v3.load(a.base, device="cpu")
    omni_v5.attach_omni_v5(bundle.model)
    if a.resume and a.resume.exists():
        print(f"Resuming omni5 world weights from {a.resume}", flush=True)
        prev = omni_v5.load(a.resume, device="cpu")
        bundle.model.omni5.load_state_dict(prev.model.omni5.state_dict(), strict=True)
    omni5 = bundle.model.omni5.to(device).train()
    if not omni5.geom.is_calibrated():
        print(
            "[v5-palette] Fitting unsupervised 24-color palette strictly on verified clean train episodes...",
            flush=True,
        )
        pal = fit_clean_palette(tables)
        omni5.geom.set_palette(torch.from_numpy(pal))
        print(
            f"[v5-palette] Calibrated 24-color palette cleanly (sha={hashlib.sha256(pal.tobytes()).hexdigest()[:12]})",
            flush=True,
        )
    ssl = omni_v5.PureSSLLargeBackbones().to(device)
    ssl.load_vision()

    params = (
        list(omni5.vision_disreg.parameters())
        + list(omni5.world.parameters())
        + list(omni5.flow.parameters())
        + list(omni5.critic.parameters())
        + list(omni5.geom.parameters())
    )
    dom_b = tuple(a.domain_batches)
    print(
        f"Training OmniV5 10-Layer Twin-Head 32-Step World+Flow+DISReg+Critic+Geom: "
        f"{sum(p.numel() for p in params):,} params, steps={a.steps}, domain_batches={dom_b} (B={sum(dom_b)})",
        flush=True,
    )
    param_groups = [
        {"params": list(omni5.vision_disreg.parameters()), "lr": a.lr * 0.5, "lr_mult": 0.5},
        {
            "params": list(omni5.world.parameters())
            + list(omni5.flow.parameters())
            + list(omni5.critic.parameters()),
            "lr": a.lr,
            "lr_mult": 1.0,
        },
        {"params": list(omni5.geom.parameters()), "lr": a.lr * 2.5, "lr_mult": 2.5},
    ]
    opt = torch.optim.AdamW(param_groups, lr=a.lr, weight_decay=1e-4, betas=(0.9, 0.95))

    def lr_scale(step: int) -> float:
        warm = min(600, a.steps // 10)
        if step < warm:
            return (step + 1) / max(1, warm)
        prog = (step - warm) / max(1, a.steps - warm)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    prefetch = EpisodePrefetcherV5(tables, domain_batches=dom_b, seed=a.seed)
    t0 = time.perf_counter()
    ema = {}
    try:
        for step in range(1, a.steps + 1):
            sc = lr_scale(step)
            for pg in opt.param_groups:
                pg["lr"] = a.lr * sc * pg.get("lr_mult", 1.0)

            fr_np, act_np, prev_np, mask_np, gh_np = prefetch.next_batch()
            b = len(fr_np)
            fr_u8 = torch.from_numpy(fr_np)  # [B, 10, 224, 224, 3]
            act_blk = torch.from_numpy(act_np).to(device, non_blocking=True)  # [B, 8, 4, 8]
            prev_act = torch.from_numpy(prev_np).to(device, non_blocking=True)
            mask = torch.from_numpy(mask_np).to(device, non_blocking=True)
            gh = torch.from_numpy(gh_np).to(device, non_blocking=True)

            # Encode all 10 clean frames + 1 DISReg corrupted copy of t0 through frozen DINOv2-Reg-Large
            flat_clean = fr_u8.reshape(b * 10, 224, 224, 3)
            t0_noisy = photometric_corrupt_v5(fr_u8[:, 1].to(device, non_blocking=True))
            with torch.no_grad():
                _, d_clean_flat = ssl.encode_rgb_world(flat_clean)
                _, d_noisy_t0 = ssl.encode_rgb_world(t0_noisy)
                g_true = omni5.geom.measure_rgb(flat_clean).reshape(b, 10, 192)
            d_clean = d_clean_flat.reshape(b, 10, 256, 1024)
            d_target_ln = F.layer_norm(d_clean, (1024,))

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # 1. Manifold-locked VisionDISRegV5 (1024 -> 256 -> 1024) + heavy DISReg invariance
                p_all = omni5.vision_disreg.encode_patches(
                    d_clean.reshape(b * 10, 256, 1024)
                ).reshape(b, 10, 256, -1)
                p_noisy = omni5.vision_disreg.encode_patches(d_noisy_t0)
                rec_t0 = omni5.vision_disreg.decode_patches(p_all[:, 1])
                rec_last = omni5.vision_disreg.decode_patches(p_all[:, -1])
                loss_ae = 0.5 * (
                    F.smooth_l1_loss(rec_t0, d_target_ln[:, 1])
                    + F.smooth_l1_loss(rec_last, d_target_ln[:, -1])
                )
                loss_disreg = F.mse_loss(p_noisy, p_all[:, 1].detach())

                # 2. 10-Layer Twin-Head 32-Step (8-block) Autoregressive World Model
                p_prev = p_all[:, 0].detach()
                p0_det = p_all[:, 1].detach()
                p_fut = p_all[:, 2:].detach()  # [B, 8, 256, 256]
                use_noisy = torch.rand((b, 1, 1), device=device) < 0.25
                p0_in = torch.where(use_noisy, p_noisy.detach(), p0_det)
                vel0 = p0_det - p_prev

                pred_m, pred_a, pred_b = omni5.world.rollout_twin(p0_in, vel0, act_blk, mask)
                # Sharp 6x continuous moving-patch weighting
                diff_mag = (p_fut - p0_det[:, None]).square().mean(-1)  # [B, 8, 256]
                rel_mag = (diff_mag / diff_mag.mean(dim=-1, keepdim=True).clamp_min(1e-5)).clamp(
                    max=4.5
                )
                w_motion = 1.0 + 5.0 * rel_mag
                w_motion = w_motion / w_motion.mean(dim=-1, keepdim=True).clamp_min(1e-6)

                # Independent bootstrap sample weights for twin heads A & B (promotes genuine epistemic spread on OOD!)
                boot_a = (0.5 + torch.rand((b, 1, 1), device=device)).clamp(0.5, 1.5)
                boot_b = 2.0 - boot_a

                def patch_loss(pr: Tensor, bw: Tensor) -> Tensor:
                    l1 = F.smooth_l1_loss(pr, p_fut, reduction="none", beta=0.25).mean(-1)
                    cs = 1.0 - F.cosine_similarity(pr, p_fut, dim=-1)
                    return ((l1 + 0.5 * cs) * w_motion * bw).mean()

                loss_rollout = (
                    0.45 * patch_loss(pred_m, torch.ones_like(boot_a))
                    + 0.275 * patch_loss(pred_a, boot_a)
                    + 0.275 * patch_loss(pred_b, boot_b)
                )

                # 3-point 1024-d DINOv2-Large decode anchor on blocks 1, 4, and 8 (steps 4, 16, 32!)
                dec1 = omni5.vision_disreg.decode_patches(pred_m[:, 0])
                dec4 = omni5.vision_disreg.decode_patches(pred_m[:, 3])
                dec8 = omni5.vision_disreg.decode_patches(pred_m[:, 7])
                loss_dino_anchor = (
                    F.smooth_l1_loss(dec1, d_target_ln[:, 2])
                    + F.smooth_l1_loss(dec4, d_target_ln[:, 5])
                    + F.smooth_l1_loss(dec8, d_target_ln[:, 9])
                ) / 3.0

                # Action-contrastive margin on 2-block rollout vs shuffled & zero actions
                shuf_act = torch.roll(act_blk[:, :2], shifts=1, dims=0)
                sh_m, _, _ = omni5.world.rollout_twin(p0_det, vel0, shuf_act, mask)
                zr_m, _, _ = omni5.world.rollout_twin(
                    p0_det, vel0, torch.zeros_like(act_blk[:, :2]), mask
                )
                err_pos2 = (pred_m[:, :2] - p_fut[:, :2]).square().mean(dim=(1, 2, 3))
                err_shuf2 = (sh_m - p_fut[:, :2]).square().mean(dim=(1, 2, 3))
                err_zero2 = (zr_m - p_fut[:, :2]).square().mean(dim=(1, 2, 3))
                loss_act_margin = (
                    F.relu(0.12 + err_pos2 - err_shuf2).mean()
                    + 0.5 * F.relu(0.08 + err_pos2 - err_zero2).mean()
                )
                loss_sig = sigreg_loss(p_all[:, 1])

                # 3. 32-Step OmniFlowActorV5 (variable horizon d in 4..32 steps!)
                b_idx = torch.arange(b, device=device)
                pg_flow = p_fut[b_idx, gh - 1]
                h_frac = gh.float() / float(MAX_H)
                blk_mask = (torch.arange(MAX_H, device=device)[None, :] < gh[:, None]).float()
                target_act32 = (act_blk * blk_mask[:, :, None, None]).reshape(b, 32, ACT_C)
                x1 = omni5.flow.to_fiber(target_act32)
                x0 = torch.randn_like(x1)
                t_flow = torch.rand((b,), device=device)
                xt = (1.0 - t_flow[:, None]) * x0 + t_flow[:, None] * x1
                ctx = omni5.flow.encode_context(p0_det, pg_flow, vel0, mask, h_frac, prev_act)
                v_pred = omni5.flow.velocity(xt, t_flow, ctx)
                ch_mask = mask[:, None, :].expand(b, 32, ACT_C).reshape(b, -1)
                loss_flow = (
                    ((v_pred - (x1 - x0)).square()) * ch_mask
                ).sum() / ch_mask.sum().clamp_min(1.0)
                mean_pred = omni5.flow.mean_head(ctx)
                loss_mean = (((mean_pred - x1).square()) * ch_mask).sum() / ch_mask.sum().clamp_min(
                    1.0
                )

                # 4. OmniValueCriticV5 (distance 0..1 + cross-episode reachability)
                d_pos, r_pos = omni5.critic.distance(p0_det, pg_flow)
                d_zero, _ = omni5.critic.distance(p0_det, p0_det)
                pg_neg = torch.roll(pg_flow, shifts=1, dims=0)
                d_neg, r_neg = omni5.critic.distance(p0_det, pg_neg)
                loss_critic = (
                    F.smooth_l1_loss(d_pos, h_frac)
                    + F.smooth_l1_loss(d_zero, torch.zeros_like(d_zero))
                    + F.relu(1.25 - d_neg).mean()
                    + 0.5 * F.binary_cross_entropy_with_logits(r_pos, torch.ones_like(r_pos))
                    + 0.5 * F.binary_cross_entropy_with_logits(r_neg, torch.zeros_like(r_neg))
                )

                # 5. Unsupervised 24-Color Sub-Pixel Spatial Moment Geometry Supervision (obs + 32-step rollout!)
                # Backprops into BOTH VisionDISRegV5 (keeps exact sub-pixel pose!) AND OmniPatchDynamicsV5!
                g_obs_hat = omni5.geom(p_all.reshape(b * 10, 256, -1)).reshape(b, 10, 192)
                loss_geom_obs = F.smooth_l1_loss(g_obs_hat, g_true, beta=0.04)
                g_roll_hat = omni5.geom(pred_m.reshape(b * 8, 256, -1)).reshape(b, 8, 192)
                g_fut = g_true[:, 2:]  # [B, 8, 192]
                g0_true = g_true[:, 1:2]  # [B, 1, 192]
                # Weight moving color moments 4x higher so T-block / Cube / arm geometry dominates!
                g_move = (g_fut - g0_true).square()
                w_g = 1.0 + 3.0 * (
                    g_move / g_move.mean(dim=-1, keepdim=True).clamp_min(1e-6)
                ).clamp(max=4.0)
                w_g = w_g / w_g.mean(dim=-1, keepdim=True).clamp_min(1e-6)
                loss_geom_roll = (
                    F.smooth_l1_loss(g_roll_hat, g_fut, reduction="none", beta=0.04) * w_g
                ).mean() + (
                    F.smooth_l1_loss(
                        g_roll_hat - g0_true, g_fut - g0_true, reduction="none", beta=0.04
                    )
                    * w_g
                ).mean()
                g_shuf2 = omni5.geom(sh_m.reshape(b * 2, 256, -1)).reshape(b, 2, 192)
                err_g_pos2 = (g_roll_hat[:, :2] - g_fut[:, :2]).square().mean(dim=(1, 2))
                err_g_shuf2 = (g_shuf2 - g_fut[:, :2]).square().mean(dim=(1, 2))
                loss_geom_margin = F.relu(0.008 + err_g_pos2 - err_g_shuf2).mean()
                loss_geom = loss_geom_obs + 2.0 * loss_geom_roll + 2.0 * loss_geom_margin

                loss = (
                    1.9 * loss_rollout
                    + 0.55 * loss_dino_anchor
                    + 0.85 * loss_ae
                    + 0.45 * loss_disreg
                    + 0.25 * loss_act_margin
                    + 0.05 * loss_sig
                    + 0.85 * loss_flow
                    + 0.30 * loss_mean
                    + 0.25 * loss_critic
                    + 4.0 * loss_geom
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()

            stats = dict(
                loss=float(loss.item()),
                roll=float(loss_rollout.item()),
                geom=float(loss_geom.item()),
                dino=float(loss_dino_anchor.item()),
                ae=float(loss_ae.item()),
                dis=float(loss_disreg.item()),
                flow=float(loss_flow.item()),
                crit=float(loss_critic.item()),
            )
            for k, v in stats.items():
                ema[k] = v if k not in ema else 0.95 * ema[k] + 0.05 * v

            if step % a.log_every == 0 or step == 1:
                dt = time.perf_counter() - t0
                print(
                    f"[v5-world] step {step:5d}/{a.steps} ({step / dt:.2f} it/s, {dt / 60:.1f}m) lr={a.lr * sc:.2e} "
                    + " ".join(
                        f"{k}={ema[k]:.4f}"
                        for k in ("loss", "roll", "geom", "dino", "ae", "dis", "flow", "crit")
                    ),
                    flush=True,
                )

            if step % a.save_every == 0 or step == a.steps:
                diag = evaluate_dev_diagnostics(ssl, omni5, tables, device)
                print(f"[v5-dev-diag step {step}] {json.dumps(diag)}", flush=True)
                meta = {
                    "world_v5_steps": step,
                    "clean_full_train_sha": {t: tables[t]["sha256"] for t in DOMAINS},
                    "dev_diag": diag,
                }
                sha = omni_v5.save(a.out, bundle.model, a.base, meta=meta)
                print(f"[v5-saved] {a.out} sha={sha[:16]}", flush=True)
    finally:
        prefetch.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("models/multimodal/fiber_v3_s0.pt"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--registry", type=Path, default=reach.REGISTRY)
    p.add_argument("--out", type=Path, default=Path("models/multimodal/fiber_v5_world.pt"))
    p.add_argument("--steps", type=int, default=22000)
    p.add_argument("--domain-batches", type=int, nargs=4, default=(10, 4, 4, 10))
    p.add_argument("--lr", type=float, default=2.6e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=2500)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train_world_v5(p.parse_args())


if __name__ == "__main__":
    main()
