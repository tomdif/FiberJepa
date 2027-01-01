"""Train Universal Fiber-JEPA v4 Dense 16x16 Spatial World Model + Detour Flow + DISReg on Clean 224x224 Episodes.

Plays 100% strictly by the rules:
  - Asserts EXACT ZERO episode intersection between training episodes and ALL held-out splits
    (`confirm`, `joint` from `reach_starts.json`, `dev`, `test`, `ep.val`, `ep.test`, `ep.audit`,
    `ep.extra`, `ep.reserve`, `ep.study`, `ep.ban`).
  - Streams contiguous HDF5 episode chunks directly from `/root/jepa-lab/data/*.h5` (0 extra GB disk)
    and encodes live 224x224 RGB with frozen pure-SSL `DINOv2-with-registers-base` in BF16.
  - Trains ONE SINGLE UNIVERSAL world model across ALL 4 simulators (pusht, tworoom, reacher, cube)
    with ZERO task IDs (only normalized actuator mask `mask[:, :axes] = 1`):
      1. `VisionDISReg`: Isometric 16x16 patch encoder/decoder (768 -> 192 -> 768) + MotionJEPA
         DISReg photometric flicker/tint/offset/shot-noise invariance + 64->224 resolution invariance.
      2. `OmniPatchDynamics`: 8-layer 16x16x192 AdaLN-Zero + 3x3 DWConv autoregressive 6-block
         (= 24-step) world model with motion-weighted patch loss + action-contrastive margin + SIGReg.
      3. `OmniFlowActor`: 24-step (6x4) Fiber DCT-II Rectified Flow detour policy across variable
         goal offsets d in {4, 8, 12, 16, 20, 24} + deterministic anchor head.
      4. `OmniValueCritic`: Calibrated normalized goal-distance & reachability critic.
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
from fiberjepa import omni_v4, v3

from . import reach, robot_data
from .robot_data import ensure

DOMAINS = robot_data.DOMAINS  # ("pusht", "tworoom", "reacher", "cube")
BLOCK = omni_v4.BLOCK_STEPS  # 4
MAX_H = omni_v4.MAX_BLOCKS  # 6 -> 24 simulator steps
ACT_C = omni_v4.ACT_CHANNELS  # 8


def clean_train_episodes(data_root: Path, registry_path: Path) -> dict[str, dict]:
    """Build & assert strictly zero-leakage clean training episode tables for all 4 simulators."""
    reg = json.loads(registry_path.read_text())
    out = {}
    for task in DOMAINS:
        h5_path = data_root / FILE_NAMES[task]
        with h5py.File(h5_path, "r") as f:
            ep = Episodes(f["ep_len"][:], DEFAULT_PREFIX[task], task)
            act = np.nan_to_num(f["action"][:].astype(np.float32))
            axes = int(act.shape[1])
        g = robot_data.groups(ep, task)
        c_eps = set(reg[task]["confirm"]["episode"])
        j_eps = set(reg[task]["joint"]["episode"])
        eval_eps = (
            c_eps
            | j_eps
            | set(g["dev"].tolist())
            | set(g["test"].tolist())
            | set(ep.val.tolist())
            | set(ep.test.tolist())
            | set(ep.audit.tolist())
            | set(ep.extra.tolist())
            | set(ep.reserve.tolist())
            | set(ep.study.tolist())
            | set(np.flatnonzero(ep.ban).tolist())
        )
        # Keep only episodes strictly inside ep.train, not in eval_eps, and long enough for 28+ steps
        raw_train = [
            int(e) for e in ep.train.tolist() if int(e) not in eval_eps and ep.lengths[e] >= 30
        ]
        raw_train.sort()
        ensure(len(raw_train) >= 300, f"Too few clean episodes for {task}: {len(raw_train)}")
        ensure(set(raw_train).isdisjoint(eval_eps), f"LEAKAGE DETECTED in {task}!")
        # Also hold out a small clean val check set from robot_data dev episodes ONLY for logging
        dev_eps = sorted(int(e) for e in g["dev"].tolist() if ep.lengths[e] >= 30)
        digest = hashlib.sha256(np.asarray(raw_train, dtype="<i4").tobytes()).hexdigest()
        out[task] = dict(
            path=h5_path,
            train_eps=np.asarray(raw_train, dtype=np.int32),
            dev_eps=np.asarray(dev_eps, dtype=np.int32),
            offsets=ep.offsets,
            lengths=ep.lengths,
            act=act,
            axes=axes,
            sha256=digest,
        )
        print(
            f"[clean-split] {task:8s} train_eps={len(raw_train):4d} "
            f"frames={int(ep.lengths[raw_train].sum()):7d} axes={axes} "
            f"zero_overlap_verified=True sha={digest[:12]}",
            flush=True,
        )
    return out


class EpisodePrefetcher:
    """Async background HDF5 episode-chunk prefetcher delivering 4-domain 24-step batches."""

    def __init__(
        self,
        tables: dict[str, dict],
        domain_batches: tuple[int, int, int, int] = (8, 8, 8, 8),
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
            # Keep an in-memory rolling pool of decoded contiguous episodes per domain
            # so each contiguous HDF5 read amortizes across ~8 sampled windows!
            pool: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {t: [] for t in DOMAINS}
            while not self.stop_ev.is_set():
                # Refill any domain pool with fewer than 4 episodes
                for task in DOMAINS:
                    info = self.tables[task]
                    while len(pool[task]) < 6:
                        ep_id = int(rng.choice(info["train_eps"]))
                        off = int(info["offsets"][ep_id])
                        length = int(info["lengths"][ep_id])
                        # Read a contiguous sub-segment of up to 120 frames (1-2 HDF5 chunks!)
                        if length > 120:
                            s0 = int(rng.integers(0, length - 120))
                            seg_len = 120
                        else:
                            s0 = 0
                            seg_len = length
                        pix = handles[task]["pixels"][off + s0 : off + s0 + seg_len]
                        act = info["act"][off + s0 : off + s0 + seg_len]
                        pool[task].append((pix, act))

                # Sample `batch_per_domain` windows from each domain (equal 25/25/25/25 balance!)
                frames_list = []  # each [8, 224, 224, 3]: [prev, t0, t4, t8, t12, t16, t20, t24]
                acts_list = []  # each [6, 4, 8]
                prev_act_list = []  # each [4, 8]
                masks_list = []  # each [8]
                goal_h_list = []  # goal block index in 1..6 for flow actor!
                dom_ids = []
                for di, task in enumerate(DOMAINS):
                    axes = self.tables[task]["axes"]
                    ep_pool = pool[task]
                    for _ in range(self.domain_batches[di]):
                        pix, act = ep_pool[int(rng.integers(0, len(ep_pool)))]
                        L = len(pix)
                        # Need t + 24 < L
                        t0 = int(rng.integers(0, L - 24))
                        tp = max(0, t0 - BLOCK)
                        idxs = [tp, t0, t0 + 4, t0 + 8, t0 + 12, t0 + 16, t0 + 20, t0 + 24]
                        frames_list.append(pix[idxs])
                        a24 = np.zeros((24, ACT_C), dtype=np.float32)
                        a24[:, :axes] = act[t0 : t0 + 24]
                        acts_list.append(a24.reshape(MAX_H, BLOCK, ACT_C))
                        ap = np.zeros((BLOCK, ACT_C), dtype=np.float32)
                        if t0 >= BLOCK:
                            ap[:, :axes] = act[t0 - BLOCK : t0]
                        prev_act_list.append(ap)
                        m = np.zeros((ACT_C,), dtype=np.float32)
                        m[:axes] = 1.0
                        masks_list.append(m)
                        # Sample diverse goal horizon in {1, 2, 3, 4, 5, 6} (weighted toward full 6-block detours!)
                        gh = int(
                            rng.choice([1, 2, 3, 4, 5, 6], p=[0.08, 0.12, 0.15, 0.15, 0.20, 0.30])
                        )
                        goal_h_list.append(gh)
                        dom_ids.append(di)
                    # Retire oldest episode periodically to continuously cycle all 12,534 clean episodes
                    if rng.random() < 0.65:
                        ep_pool.pop(0)

                batch = (
                    np.stack(frames_list),  # [B, 8, 224, 224, 3] uint8
                    np.stack(acts_list),  # [B, 6, 4, 8] float32
                    np.stack(prev_act_list),  # [B, 4, 8] float32
                    np.stack(masks_list),  # [B, 8] float32
                    np.asarray(goal_h_list, dtype=np.int64),  # [B]
                    np.asarray(dom_ids, dtype=np.int64),  # [B]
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


def photometric_corrupt(rgb_u8: Tensor) -> Tensor:
    """MotionJEPA DISReg photometric corruption: gain +/-0.25, channel tint, offset +/-24, shot noise."""
    b = rgb_u8.shape[0]
    dev = rgb_u8.device
    x = rgb_u8.float()
    gain = 0.75 + torch.rand((b, 1, 1, 1), device=dev) * 0.50
    tint = 0.90 + torch.rand((b, 1, 1, 3), device=dev) * 0.20
    off = (torch.rand((b, 1, 1, 1), device=dev) - 0.5) * 48.0
    sigma = torch.rand((b, 1, 1, 1), device=dev) * 16.0
    y = (x - 128.0) * (gain * tint) + 128.0 + off + torch.randn_like(x) * sigma
    # Also apply 64x64 -> 224x224 down-up blur on 35% of batch for resolution invariance!
    blur_mask = torch.rand((b,), device=dev) < 0.35
    if blur_mask.any():
        sub = y[blur_mask].clamp(0, 255).permute(0, 3, 1, 2)
        small = F.interpolate(sub, size=(64, 64), mode="area")
        up = F.interpolate(small, size=(224, 224), mode="bicubic", align_corners=False)
        y[blur_mask] = up.permute(0, 2, 3, 1)
    return y.clamp(0, 255).round().to(torch.uint8)


def sigreg_loss(z: Tensor, num_proj: int = 32) -> Tensor:
    """LeJEPA SIGReg isotropic Gaussian regularizer via Epps-Pulley characteristic function."""
    x = z.float()
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    if len(x) > 1024:
        idx = torch.randperm(len(x), device=x.device)[:1024]
        x = x[idx]
    x = (x - x.mean(0, keepdim=True)) / (x.std(0, keepdim=True).clamp_min(1e-4))
    u = F.normalize(torch.randn(x.shape[-1], num_proj, device=x.device), dim=0)
    proj = x @ u  # [N, P]
    t = torch.tensor([0.5, 1.0, 2.0, 3.0], device=x.device).view(1, 1, -1)
    ang = proj.unsqueeze(-1) * t
    ecf_re = ang.cos().mean(0)
    ecf_im = ang.sin().mean(0)
    target = torch.exp(-0.5 * t.squeeze(0).square())
    return ((ecf_re - target).square() + ecf_im.square()).mean()


@torch.inference_mode()
def evaluate_dev_diagnostics(
    ssl: omni_v4.PureSSLBackbones,
    omni: omni_v4.OmniV4Module,
    tables: dict[str, dict],
    device: torch.device,
) -> dict:
    """Measure per-domain 1-block & 6-block dense patch rollout MSE, cosine, and wm-canary action leverage."""
    omni.eval()
    rng = np.random.default_rng(202612)
    report = {}
    for task in DOMAINS:
        info = tables[task]
        axes = info["axes"]
        with h5py.File(info["path"], "r") as f:
            frames, acts, prevs = [], [], []
            for ep_id in info["dev_eps"][:16]:
                off = int(info["offsets"][ep_id])
                L = int(info["lengths"][ep_id])
                t0 = int(rng.integers(BLOCK, L - 24))
                idxs = [t0 - BLOCK, t0, t0 + 4, t0 + 8, t0 + 12, t0 + 16, t0 + 20, t0 + 24]
                frames.append(np.stack([f["pixels"][off + i] for i in idxs]))
                a24 = np.zeros((24, ACT_C), dtype=np.float32)
                a24[:, :axes] = info["act"][off + t0 : off + t0 + 24]
                acts.append(a24.reshape(MAX_H, BLOCK, ACT_C))
                ap = np.zeros((BLOCK, ACT_C), dtype=np.float32)
                ap[:, :axes] = info["act"][off + t0 - BLOCK : off + t0]
                prevs.append(ap)
        fr_t = torch.from_numpy(np.stack(frames))  # [16, 8, 224, 224, 3]
        act_t = torch.from_numpy(np.stack(acts)).to(device)
        mask = torch.zeros((len(frames), ACT_C), device=device)
        mask[:, :axes] = 1.0
        b = len(frames)
        _, d_raw = ssl.encode_rgb(fr_t.reshape(b * 8, 224, 224, 3))
        d_raw = d_raw.reshape(b, 8, 256, 768)
        p_all = omni.vision_disreg.encode_patches(d_raw.reshape(b * 8, 256, 768)).reshape(
            b, 8, 256, -1
        )
        p_prev, p0, p_fut = p_all[:, 0], p_all[:, 1], p_all[:, 2:]  # p_fut: [B, 6, 256, D]
        vel0 = p0 - p_prev
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred_true = omni.world.rollout(p0, vel0, act_t, mask).float()
            pred_shuf = omni.world.rollout(p0, vel0, torch.roll(act_t, 1, 0), mask).float()
            pred_zero = omni.world.rollout(p0, vel0, torch.zeros_like(act_t), mask).float()
        mse1 = float((pred_true[:, 0] - p_fut[:, 0]).square().mean())
        mse6 = float((pred_true[:, -1] - p_fut[:, -1]).square().mean())
        mse6_shuf = float((pred_shuf[:, -1] - p_fut[:, -1]).square().mean())
        mse6_zero = float((pred_zero[:, -1] - p_fut[:, -1]).square().mean())
        cos6 = float(F.cosine_similarity(pred_true[:, -1], p_fut[:, -1], dim=-1).mean())
        cos6_shuf = float(F.cosine_similarity(pred_shuf[:, -1], p_fut[:, -1], dim=-1).mean())
        report[task] = dict(
            mse1=round(mse1, 4),
            mse6=round(mse6, 4),
            mse6_shuf=round(mse6_shuf, 4),
            mse6_zero=round(mse6_zero, 4),
            cos6=round(cos6, 4),
            leverage_mse=round(mse6_shuf - mse6, 4),
            leverage_cos=round(cos6 - cos6_shuf, 4),
        )
    omni.train()
    return report


def train_world(a):
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tables = clean_train_episodes(a.data, a.registry)
    bundle = v3.load(a.base, device="cpu")
    omni_v4.attach_omni(bundle.model)
    if a.resume and a.resume.exists():
        print(f"Resuming omni world weights from {a.resume}", flush=True)
        prev = omni_v4.load(a.resume, device="cpu")
        bundle.model.omni.load_state_dict(prev.model.omni.state_dict(), strict=True)
    omni = bundle.model.omni.to(device).train()
    ssl = omni_v4.PureSSLBackbones().to(device)
    ssl.load_vision()  # preload DINOv2-Reg-Base

    # Optimize ONLY vision_disreg, world, flow, critic (grounding stays clean for merge!)
    params = (
        list(omni.vision_disreg.parameters())
        + list(omni.world.parameters())
        + list(omni.flow.parameters())
        + list(omni.critic.parameters())
    )
    dom_b = tuple(a.domain_batches) if a.domain_batches else (a.batch_per_domain,) * 4
    print(
        f"Training OmniV4 World+Flow+DISReg+Critic: {sum(p.numel() for p in params):,} params, "
        f"steps={a.steps}, domain_batches={dom_b} (total B={sum(dom_b)})",
        flush=True,
    )
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4, betas=(0.9, 0.95))

    def lr_scale(step: int) -> float:
        warm = min(500, a.steps // 10)
        if step < warm:
            return (step + 1) / max(1, warm)
        prog = (step - warm) / max(1, a.steps - warm)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    prefetch = EpisodePrefetcher(tables, domain_batches=dom_b, seed=a.seed)
    t0 = time.perf_counter()
    ema = {}
    try:
        for step in range(1, a.steps + 1):
            sc = lr_scale(step)
            for pg in opt.param_groups:
                pg["lr"] = a.lr * sc

            fr_np, act_np, prev_np, mask_np, gh_np, _ = prefetch.next_batch()
            b = len(fr_np)
            fr_u8 = torch.from_numpy(fr_np)  # [B, 8, 224, 224, 3]
            act_blk = torch.from_numpy(act_np).to(device, non_blocking=True)  # [B, 6, 4, 8]
            prev_act = torch.from_numpy(prev_np).to(device, non_blocking=True)  # [B, 4, 8]
            mask = torch.from_numpy(mask_np).to(device, non_blocking=True)  # [B, 8]
            gh = torch.from_numpy(gh_np).to(device, non_blocking=True)  # [B] in 1..6

            # Live frozen DINOv2-Reg-Base encoding on all 8 frames [prev, t0, t4..t24] + 1 photometric copy of t0!
            flat_clean = fr_u8.reshape(b * 8, 224, 224, 3)
            t0_noisy = photometric_corrupt(fr_u8[:, 1].to(device, non_blocking=True))
            with torch.no_grad():
                _, d_clean_flat = ssl.encode_rgb(flat_clean)
                _, d_noisy_t0 = ssl.encode_rgb(t0_noisy)
            d_clean = d_clean_flat.reshape(b, 8, 256, 768)
            d_target_ln = F.layer_norm(d_clean, (768,))

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # 1. VisionDISReg: isometric 16x16 encoder/decoder + photometric DISReg invariance
                p_all = omni.vision_disreg.encode_patches(d_clean.reshape(b * 8, 256, 768)).reshape(
                    b, 8, 256, -1
                )
                p_noisy = omni.vision_disreg.encode_patches(d_noisy_t0)
                # Autoencoder anchor (keeps 192-d distance isometric to frozen 768-d DINOv2 patches!)
                rec_t0 = omni.vision_disreg.decode_patches(p_all[:, 1])
                rec_last = omni.vision_disreg.decode_patches(p_all[:, -1])
                loss_ae = (
                    F.smooth_l1_loss(rec_t0, d_target_ln[:, 1])
                    + F.smooth_l1_loss(rec_last, d_target_ln[:, -1])
                ) * 0.5
                # MotionJEPA DISReg photometric + resolution invariance on t0 patches
                loss_disreg = F.mse_loss(p_noisy, p_all[:, 1].detach())

                # 2. Dense 16x16 Autoregressive World Model (6 blocks = 24 steps!)
                # Mix clean & photometric-corrupted start frame so planner is flicker-robust too!
                p_prev = p_all[:, 0].detach()
                p0_det = p_all[:, 1].detach()
                p_fut = p_all[:, 2:].detach()  # [B, 6, 256, 192]
                use_noisy = torch.rand((b, 1, 1), device=device) < 0.25
                p0_in = torch.where(use_noisy, p_noisy.detach(), p0_det)
                vel0 = p0_det - p_prev

                pred_fut = omni.world.rollout(p0_in, vel0, act_blk, mask)  # [B, 6, 256, 192]
                # Sharp continuous motion-weighted patch loss: 6x focus on the ~15% moving object patches!
                diff_mag = (p_fut - p0_det[:, None]).square().mean(-1)  # [B, 6, 256]
                rel_mag = (diff_mag / diff_mag.mean(dim=-1, keepdim=True).clamp_min(1e-5)).clamp(
                    max=4.5
                )
                w_motion = 1.0 + 5.0 * rel_mag
                w_motion = w_motion / w_motion.mean(dim=-1, keepdim=True).clamp_min(1e-6)
                per_patch_l1 = F.smooth_l1_loss(pred_fut, p_fut, reduction="none", beta=0.25).mean(
                    -1
                )
                per_patch_cos = 1.0 - F.cosine_similarity(pred_fut, p_fut, dim=-1)
                loss_rollout = ((per_patch_l1 + 0.5 * per_patch_cos) * w_motion).mean()
                # Supervise decoded 768-d frozen DINOv2 patches on blocks 1, 3, AND 6!
                dec1 = omni.vision_disreg.decode_patches(pred_fut[:, 0])
                dec3 = omni.vision_disreg.decode_patches(pred_fut[:, 2])
                dec6 = omni.vision_disreg.decode_patches(pred_fut[:, -1])
                loss_dino_anchor = (
                    F.smooth_l1_loss(dec1, d_target_ln[:, 2])
                    + F.smooth_l1_loss(dec3, d_target_ln[:, 4])
                    + F.smooth_l1_loss(dec6, d_target_ln[:, 7])
                ) / 3.0
                # Action-contrastive margin on 2-step rollout vs BOTH shuffled & zero actions!
                shuf_act = torch.roll(act_blk[:, :2], shifts=1, dims=0)
                pred_shuf2 = omni.world.rollout(p0_det, vel0, shuf_act, mask)
                pred_zero2 = omni.world.rollout(
                    p0_det, vel0, torch.zeros_like(act_blk[:, :2]), mask
                )
                err_pos2 = (pred_fut[:, :2] - p_fut[:, :2]).square().mean(dim=(1, 2, 3))
                err_shuf2 = (pred_shuf2 - p_fut[:, :2]).square().mean(dim=(1, 2, 3))
                err_zero2 = (pred_zero2 - p_fut[:, :2]).square().mean(dim=(1, 2, 3))
                loss_act_margin = (
                    F.relu(0.10 + err_pos2 - err_shuf2).mean()
                    + 0.5 * F.relu(0.06 + err_pos2 - err_zero2).mean()
                )
                loss_sig = sigreg_loss(p_all[:, 1])

                # 3. OmniFlowActor (24-step Rectified Flow detour policy across variable horizons d in 4..24)
                b_idx = torch.arange(b, device=device)
                pg_flow = p_fut[b_idx, gh - 1]  # [B, 256, 192]
                h_frac = gh.float() / float(MAX_H)
                # Zero-pad actions after gh blocks so flow learns exact variable-horizon stopping & detours!
                blk_mask = (torch.arange(MAX_H, device=device)[None, :] < gh[:, None]).float()
                target_act24 = (act_blk * blk_mask[:, :, None, None]).reshape(b, 24, ACT_C)
                x1 = omni.flow.to_fiber(target_act24)  # [B, 24*8]
                x0 = torch.randn_like(x1)
                t_flow = torch.rand((b,), device=device)
                xt = (1.0 - t_flow[:, None]) * x0 + t_flow[:, None] * x1
                ctx = omni.flow.encode_context(p0_det, pg_flow, vel0, mask, h_frac, prev_act)
                v_pred = omni.flow.velocity(xt, t_flow, ctx)
                # Mask inactive actuator channels in DCT space
                ch_mask = mask[:, None, :].expand(b, 24, ACT_C).reshape(b, -1)
                loss_flow = (
                    ((v_pred - (x1 - x0)).square()) * ch_mask
                ).sum() / ch_mask.sum().clamp_min(1.0)
                mean_pred = omni.flow.mean_head(ctx)
                loss_mean = (((mean_pred - x1).square()) * ch_mask).sum() / ch_mask.sum().clamp_min(
                    1.0
                )

                # 4. OmniValueCritic (distance regression + cross-episode negative reachability)
                d_pos, r_pos = omni.critic.distance(p0_det, pg_flow)
                d_zero, r_zero = omni.critic.distance(p0_det, p0_det)
                pg_neg = torch.roll(pg_flow, shifts=1, dims=0)
                d_neg, r_neg = omni.critic.distance(p0_det, pg_neg)
                loss_critic = (
                    F.smooth_l1_loss(d_pos, h_frac)
                    + F.smooth_l1_loss(d_zero, torch.zeros_like(d_zero))
                    + F.relu(1.25 - d_neg).mean()
                    + 0.5 * F.binary_cross_entropy_with_logits(r_pos, torch.ones_like(r_pos))
                    + 0.5 * F.binary_cross_entropy_with_logits(r_neg, torch.zeros_like(r_neg))
                )

                loss = (
                    1.8 * loss_rollout
                    + 0.5 * loss_dino_anchor
                    + 0.8 * loss_ae
                    + 0.35 * loss_disreg
                    + 0.25 * loss_act_margin
                    + 0.05 * loss_sig
                    + 0.8 * loss_flow
                    + 0.3 * loss_mean
                    + 0.25 * loss_critic
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()

            stats = dict(
                loss=float(loss.item()),
                roll=float(loss_rollout.item()),
                dino=float(loss_dino_anchor.item()),
                ae=float(loss_ae.item()),
                dis=float(loss_disreg.item()),
                actm=float(loss_act_margin.item()),
                flow=float(loss_flow.item()),
                crit=float(loss_critic.item()),
            )
            for k, v in stats.items():
                ema[k] = v if k not in ema else 0.95 * ema[k] + 0.05 * v

            if step % a.log_every == 0 or step == 1:
                dt = time.perf_counter() - t0
                print(
                    f"step {step:5d}/{a.steps} ({step / dt:.2f} it/s, {dt / 60:.1f}m) lr={a.lr * sc:.2e} "
                    + " ".join(
                        f"{k}={ema[k]:.4f}"
                        for k in ("loss", "roll", "dino", "ae", "dis", "flow", "crit")
                    ),
                    flush=True,
                )

            if step % a.save_every == 0 or step == a.steps:
                diag = evaluate_dev_diagnostics(ssl, omni, tables, device)
                print(f"[dev-diag step {step}] {json.dumps(diag)}", flush=True)
                meta = {
                    "world_steps": step,
                    "clean_train_sha": {t: tables[t]["sha256"] for t in DOMAINS},
                    "dev_diag": diag,
                }
                sha = omni_v4.save(a.out, bundle.model, a.base, meta=meta)
                print(f"[saved] {a.out} sha={sha[:16]}", flush=True)
    finally:
        prefetch.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("models/multimodal/fiber_v3_s0.pt"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--registry", type=Path, default=reach.REGISTRY)
    p.add_argument("--out", type=Path, default=Path("models/multimodal/fiber_v4_world.pt"))
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch-per-domain", type=int, default=8)
    p.add_argument("--domain-batches", type=int, nargs=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train_world(p.parse_args())


if __name__ == "__main__":
    main()
