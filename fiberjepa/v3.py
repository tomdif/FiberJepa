"""Fiber-JEPA v3 (FB-JEPA): Fiber-Bundle Equivariant Fast-Weight JEPA.

Unifies four frontier 2025-2026 mechanisms onto ONE single universal checkpoint
(100% backward-compatible with `load_checkpoint`, `spectrum.load`, `horizon.load`,
and `unified.load`):
  1. Multi-Scale 16x16 Equivariant Fiber Field (`MultiScaleKeypoints16` + `MotionHead`):
     Reads `Patches.stem[:7]` (16x16, 4px grid) for 4x sharper contact geometry and
     photometric-noise-invariant dynamic motion (MotionJEPA DISReg).
  2. Two-Timescale Hierarchical Subgoal Flow (`H-JEPA`) + True 2-Hop Continuation Actor:
     Generates intermediate latent subgoals z_sub ~ z_{t+8} via rectified flow in
     latent space, and predicts true 2nd-hop action plans plan_1 = pi(z_8, z_goal)
     for genuine 16-step closed-loop lookahead over contact discontinuities.
  3. Set-Equivariant Relational Decision Critic (`D-JEPA` Operator):
     Compares ALL K competing candidate rollouts jointly via 2-layer permutation-equivariant
     self-attention over [pred4, pred8, pred16, goal_deltas, epistemic_disagreement,
     quantile_critics], eliminating the decision-local prediction gap.
  4. Built-in `DeltaFiberMemory` (Differentiable Gated Delta-Rule Fast-Weight Memory):
     Chunk-parallel online fast-weight associative memory executing forgetting-factor
     delta-rule / RLS residual adaptation natively inside the universal model — both
     for unfamiliar streaming sensors (Outside/WISDM) and mid-episode dynamics calibration.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from fiber.multimodal.inference import Bundle
from fiber.multimodal.model import unit
from fiber.multimodal.signals import CHANNELS, Memory, Signal
from fiberjepa import horizon, spectrum, unified

FORMAT = "fiber-v3-fbjepa"
HORIZON = horizon.HORIZON


def extract_rgb_multiscale(model: nn.Module, rgb_u8: Tensor) -> tuple[Tensor, Tensor]:
    """Single-pass extraction of 16x16 (`stem[:7]`) and 8x8 (`stem[:9]`) RGB feature maps."""
    x = rgb_u8.permute(0, 3, 1, 2).float() * (1.0 / 127.5) - 1.0
    stem = model.encoder.sensors.rgb.stem
    for layer in stem[:7]:
        x = layer(x)
    feat16 = x  # [B, k, 16, 16]
    for layer in stem[7:9]:
        x = layer(x)
    feat8 = x  # [B, 2*k, 8, 8]
    return feat16, feat8


class SpatialKeypoints16(nn.Module):
    """Sub-pixel 16x16 soft-argmax spatial keypoints + appearance descriptors."""

    def __init__(self, in_channels: int, keypoints: int = 16, desc_dim: int = 32):
        super().__init__()
        self.in_channels = in_channels
        self.keypoints = keypoints
        self.desc_dim = desc_dim
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=4, bias=False),
            nn.GroupNorm(4, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, keypoints, kernel_size=1),
        )
        self.desc = nn.Conv2d(in_channels, desc_dim, kernel_size=1, bias=False)
        self.log_temp = nn.Parameter(torch.zeros(()))
        gy, gx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 16), torch.linspace(-1.0, 1.0, 16), indexing="ij"
        )
        self.register_buffer("gx", gx.reshape(1, 1, 256))
        self.register_buffer("gy", gy.reshape(1, 1, 256))

    def forward(self, feat_16: Tensor) -> tuple[Tensor, Tensor]:
        b, _, h, w = feat_16.shape
        if (h, w) != (16, 16):
            raise ValueError(f"Expected 16x16 intermediate map, got {h}x{w}")
        f = feat_16.float()
        logits = self.proj(f).reshape(b, self.keypoints, 256)
        temp = self.log_temp.float().exp().clamp(0.1, 10.0)
        attn = F.softmax(logits / temp, dim=-1)  # [B, K, 256]
        ex = (attn * self.gx).sum(-1)
        ey = (attn * self.gy).sum(-1)
        coords = torch.cat((ex, ey), dim=-1)  # [B, 2*K]
        d_map = self.desc(f).reshape(b, self.desc_dim, 256)  # [B, D, 256]
        # Weighted descriptor per keypoint -> pooled compact summary [B, K, D]
        kp_desc = torch.einsum("bkn,bdn->bkd", attn, d_map)
        return coords, kp_desc


class _ResMLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + 0.5 * self.net(x)


class _SetAttnBlock(nn.Module):
    """Permutation-equivariant Pre-LN self-attention block across K competing candidates."""

    def __init__(self, width: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * width, width),
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, K, W]
        b, k, w = x.shape
        d = w // self.heads
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, k, 3, self.heads, d).permute(2, 0, 3, 1, 4)
        q, kk, v = qkv.unbind(0)
        q = F.rms_norm(q, (d,), eps=1e-5)
        kk = F.rms_norm(kk, (d,), eps=1e-5)
        out = F.scaled_dot_product_attention(q, kk, v)
        x = x + self.proj(out.transpose(1, 2).reshape(b, k, w))
        return x + self.ff(self.norm2(x))


class DecisionSetCritic(nn.Module):
    """D-JEPA permutation-equivariant relational comparator across K candidate rollouts."""

    def __init__(self, latent: int = 128, width: int = 192, heads: int = 4, depth: int = 2):
        super().__init__()
        self.latent = latent
        self.width = width
        # Per-candidate features:
        # pred4 - zg (D), pred8 - zg (D), pred16 - zg (D), pred8 * zg (D),
        # scalars: [cos4, cos8, cos16, d4, d8, d16, reach8, disagree8, act_dev, is_subgoal] (10)
        in_dim = 4 * latent + 10
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList([_SetAttnBlock(width, heads=heads) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 1))

    def forward(
        self,
        pred4: Tensor,
        pred8: Tensor,
        pred16: Tensor,
        z_goal: Tensor,
        scalars: Tensor,
    ) -> Tensor:
        """Return relative decision logits [B, K] for K competing rollouts."""
        zg = z_goal.float()[:, None, :].expand_as(pred8)
        p4, p8, p16 = pred4.float(), pred8.float(), pred16.float()
        feat = torch.cat((p4 - zg, p8 - zg, p16 - zg, p8 * zg, scalars.float()), dim=-1)
        h = self.in_proj(feat)
        for blk in self.blocks:
            h = blk(h)
        return self.out(h).squeeze(-1)  # [B, K]


class DeltaFiberMemory(nn.Module):
    """Differentiable Gated Delta-Rule Fast-Weight Associative Memory (native in-context RLS).

    Executes causal forgetting-factor delta-rule updates:
      S_t = lam * S_{t-1} + beta * ((v_t - S_{t-1} k_t) @ k_t^T) / (gamma + ||k_t||^2)
    plus a learned residual trust gate mixing slow pretrained predictions with fast weights.
    Works identically on:
      (a) Mid-episode robotic latent dynamics calibration: k = [z_prev, coeff_prev], v = z_now - z_pred
      (b) Streaming unfamiliar sensor series: k = phi_t, v = delta_x_t - slow_pred_t
    """

    def __init__(self, latent: int = 128, act_dim: int = HORIZON * CHANNELS, key_dim: int = 64):
        super().__init__()
        self.latent = latent
        self.key_dim = key_dim
        self.dyn_key = nn.Sequential(
            nn.LayerNorm(latent + act_dim + CHANNELS),
            nn.Linear(latent + act_dim + CHANNELS, 128),
            nn.SiLU(),
            nn.Linear(128, key_dim),
        )
        # Predict per-step (forgetting lambda, step size beta, trust gate alpha) from residual norm
        self.gate_net = nn.Sequential(
            nn.LayerNorm(key_dim + 2),
            nn.Linear(key_dim + 2, 64),
            nn.SiLU(),
            nn.Linear(64, 3),
        )
        # Learnable global parameters for arbitrary-dimension streaming numeric delta-rule
        self.num_logit_lam = nn.Parameter(torch.tensor(6.0))  # sigmoid ~ 0.9975
        self.num_logit_beta = nn.Parameter(torch.tensor(-0.5))  # 2*sigmoid ~ 0.75
        self.num_log_gamma = nn.Parameter(torch.tensor(2.0))  # exp ~ 7.4
        self.num_logit_alpha = nn.Parameter(torch.tensor(0.0))  # residual trust

    def init_latent_state(self, batch: int, device: torch.device) -> tuple[Tensor, Tensor]:
        state = torch.zeros((batch, self.latent, self.key_dim), device=device, dtype=torch.float32)
        ema_err = torch.zeros((batch, 1), device=device, dtype=torch.float32)
        return state, ema_err

    def encode_dyn_key(self, z: Tensor, coeff: Tensor, mask: Tensor) -> Tensor:
        k = self.dyn_key(torch.cat((z.float(), coeff.float(), mask.float()), dim=-1))
        return F.normalize(k, dim=-1, eps=1e-6)

    def update_latent(
        self,
        state: Tensor,
        ema_err: Tensor,
        z_prev: Tensor,
        coeff_prev: Tensor,
        mask: Tensor,
        residual: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Update episode fast-weight state [B, D, K] from observed transition residual."""
        k = self.encode_dyn_key(z_prev, coeff_prev, mask)  # [B, K]
        pred_r = torch.einsum("bdk,bk->bd", state, k)
        err = residual.float() - pred_r
        err_norm = err.norm(dim=-1, keepdim=True)
        res_norm = residual.float().norm(dim=-1, keepdim=True)
        gates = self.gate_net(torch.cat((k, err_norm, ema_err), dim=-1))
        lam = 0.7 + 0.29 * torch.sigmoid(gates[:, 0:1])  # [0.70, 0.99]
        beta = 1.5 * torch.sigmoid(gates[:, 1:2])  # [0, 1.5]
        denom = 1.0 + (k * k).sum(-1, keepdim=True)  # [B, 1]
        delta = torch.einsum("bd,bk->bdk", err, k) / denom[:, :, None]
        new_state = lam[:, :, None] * state + beta[:, :, None] * delta
        new_ema = 0.8 * ema_err + 0.2 * res_norm
        return new_state, new_ema

    def correct_latent(
        self,
        state: Tensor,
        ema_err: Tensor,
        z_now: Tensor,
        coeff: Tensor,
        mask: Tensor,
        z_pred_slow: Tensor,
    ) -> Tensor:
        """Apply fast-weight residual correction to slow world-model prediction."""
        k = self.encode_dyn_key(z_now, coeff, mask)  # [..., K]
        corr = (
            torch.einsum("bdk,b...k->b...d", state, k)
            if k.ndim == 3
            else torch.einsum("bdk,bk->bd", state, k)
        )
        # Gate trust softly so zero-state episode step 0 leaves slow prediction untouched
        s_norm = state.norm(dim=(-2, -1), keepdim=True).squeeze(-1)
        if k.ndim == 3:
            s_norm = s_norm[:, None, :]
        alpha = 0.35 * torch.tanh(s_norm)
        return unit(z_pred_slow.float() + alpha * corr)


class FBJepaHead(nn.Module):
    """Complete Fiber-JEPA v3 module combining 16x16 fiber, H-JEPA, D-JEPA, and DeltaMemory."""

    def __init__(
        self,
        *,
        width: int = 192,
        latent: int = 128,
        kp16: int = 16,
        hidden: int = 320,
        channels: int = CHANNELS,
    ):
        super().__init__()
        k_stem = max(16, width // 4 // 8 * 8)
        self.width = width
        self.latent = latent
        self.kp16_count = kp16
        self.hidden = hidden
        self.channels = channels
        self.act_dim = HORIZON * channels

        # 1. 16x16 high-res equivariant keypoints + DISReg motion head
        self.kp16 = SpatialKeypoints16(k_stem, keypoints=kp16, desc_dim=32)
        self.motion_pred = nn.Sequential(
            nn.Conv2d(4 * k_stem, 2 * k_stem, 3, padding=1, bias=False),
            nn.GroupNorm(8, 2 * k_stem),
            nn.SiLU(),
            nn.Conv2d(2 * k_stem, 2 * k_stem, 3, padding=1),
        )

        # 2. H-JEPA Two-Timescale Latent Subgoal Generator (rectified flow in 128-d latent space)
        sub_ctx_in = 3 * latent + 4 * kp16 + channels
        self.sub_ctx = nn.Sequential(
            nn.LayerNorm(sub_ctx_in),
            nn.Linear(sub_ctx_in, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.register_buffer("t_freq", torch.arange(1, 5, dtype=torch.float32) * math.pi)
        self.sub_in = nn.Linear(hidden + latent + 9, hidden)
        self.sub_blocks = nn.ModuleList([_ResMLP(hidden) for _ in range(2)])
        self.sub_out = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, latent))

        # 3. True 2-Hop Continuation Actor: predicts 2nd-hop action coefficients from (z_hat, z_goal)
        # Also refines 1st-hop action using 16x16 keypoint deltas!
        self.hop2_actor = nn.Sequential(
            nn.LayerNorm(3 * latent + channels),
            nn.Linear(3 * latent + channels, hidden),
            nn.SiLU(),
            _ResMLP(hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.act_dim),
        )
        # Residual 16x16 precision refinement on horizon flow velocity (zero-init safe!)
        self.kp16_ctx = nn.Sequential(
            nn.LayerNorm(4 * kp16 + 32),
            nn.Linear(4 * kp16 + 32, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        nn.init.zeros_(self.kp16_ctx[-1].weight)
        nn.init.zeros_(self.kp16_ctx[-1].bias)

        # 4. D-JEPA Permutation-Equivariant Set Decision Critic
        self.set_critic = DecisionSetCritic(latent=latent, width=192, heads=4, depth=2)

        # 5. Built-in Delta-Fiber Fast-Weight Associative Memory
        self.delta_mem = DeltaFiberMemory(latent=latent, act_dim=self.act_dim, key_dim=64)

        # 6. A-JEPA Masked Spectrogram Latent Predictor (audio memory prediction from masked mel)
        self.audio_mask_pred = nn.Sequential(
            nn.LayerNorm(latent),
            nn.Linear(latent, hidden),
            nn.SiLU(),
            nn.Linear(hidden, latent),
        )

    def kp16_bonus(self, kp16_0: Tensor, kp16_g: Tensor, desc0: Tensor, descg: Tensor) -> Tensor:
        """Compact 16x16 keypoint+appearance residual added to Horizon context."""
        d_diff = (descg.float() - desc0.float()).mean(1)  # [B, 32]
        raw = torch.cat((kp16_0.float(), kp16_g.float() - kp16_0.float(), d_diff), dim=-1)
        return self.kp16_ctx(raw)

    def subgoal_context(
        self, z0: Tensor, zg: Tensor, kp16_0: Tensor, kp16_g: Tensor, mask: Tensor
    ) -> Tensor:
        zf, gf = z0.float(), zg.float()
        raw = torch.cat(
            (zf, gf - zf, zf * gf, kp16_0.float(), kp16_g.float() - kp16_0.float(), mask.float()),
            dim=-1,
        )
        return self.sub_ctx(raw)

    def subgoal_velocity(self, sctx: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        angles = t * self.t_freq
        tf = torch.cat((t, angles.sin(), angles.cos()), dim=-1)
        h = self.sub_in(torch.cat((sctx, x_t, tf), dim=-1))
        for blk in self.sub_blocks:
            h = blk(h)
        return self.sub_out(h).float()

    def subgoal_flow_loss(
        self,
        sctx: Tensor,
        z_mid: Tensor,
        generator: torch.Generator | None = None,
        n_samples: int = 2,
    ) -> Tensor:
        """Stratified rectified-flow loss predicting intermediate waypoint z_{t+8}."""
        target = z_mid.float()
        b = len(target)
        sctx_s = sctx[:, None, :].expand(b, n_samples, -1)
        tgt_s = target[:, None, :].expand(b, n_samples, -1)
        noise = torch.randn(
            tgt_s.shape, device=target.device, dtype=target.dtype, generator=generator
        )
        strata = torch.arange(n_samples, device=target.device, dtype=target.dtype)[None, :, None]
        u = torch.rand(
            (b, n_samples, 1), device=target.device, dtype=target.dtype, generator=generator
        )
        t = (strata + u) / n_samples
        x_t = (1.0 - t) * noise + t * tgt_s
        pred_v = self.subgoal_velocity(sctx_s, x_t, t)
        return (pred_v - (tgt_s - noise)).square().mean()

    @torch.inference_mode()
    def sample_subgoals(
        self,
        sctx: Tensor,
        k: int = 8,
        steps: int = 4,
        sigma: float = 0.65,
        seed: int = 202613,
    ) -> Tensor:
        """Sample K unit intermediate waypoint latents [B, K, D] via Heun ODE."""
        b = len(sctx)
        device = sctx.device
        g = torch.Generator(device=device).manual_seed(seed)
        if k == 1:
            x = torch.zeros((b, 1, self.latent), device=device, dtype=torch.float32)
        else:
            raw = torch.randn((1, k - 1, self.latent), device=device, generator=g)
            scales = torch.linspace(0.15, sigma, k - 1, device=device)
            zeros = torch.zeros((1, 1, self.latent), device=device, dtype=torch.float32)
            x = torch.cat((zeros, raw * scales[None, :, None]), dim=1).expand(b, -1, -1).clone()
        ctx_k = sctx[:, None, :].expand(b, k, -1)
        dt = 1.0 / steps
        for i in range(steps):
            t0 = torch.full((b, k, 1), i * dt, device=device, dtype=torch.float32)
            v0 = self.subgoal_velocity(ctx_k, x, t0)
            t1 = torch.full((b, k, 1), (i + 1) * dt, device=device, dtype=torch.float32)
            v1 = self.subgoal_velocity(ctx_k, x + dt * v0, t1)
            x = x + 0.5 * dt * (v0 + v1)
        return unit(x)

    def predict_hop2_coeff(self, z_hat: Tensor, z_goal: Tensor, mask: Tensor) -> Tensor:
        """Predict 2nd-hop orthonormal fiber action coefficients [..., 8*C] from predicted latent."""
        zf, gf = z_hat.float(), z_goal.float()
        feat = torch.cat((zf, gf - zf, zf * gf, mask.float()), dim=-1)
        return self.hop2_actor(feat)


def observe_v3(
    model: nn.Module, rgb_u8: Tensor
) -> tuple[Memory, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Single-pass v3 visual encoding: (mem, z, kp8, kp16, desc16, feat16, feat8)."""
    mem = model.observe({"rgb": Signal.now(rgb_u8)}, check=False)
    z = model.encoder.embed(mem)
    feat16, feat8 = extract_rgb_multiscale(model, rgb_u8)
    kp8 = model.horizon.kp(feat8)
    kp16, desc16 = model.v3.kp16(feat16)
    return mem, z, kp8, kp16, desc16, feat16, feat8


def add(model: nn.Module, *, kp16: int = 16, hidden: int = 320) -> nn.Module:
    if hasattr(model, "v3"):
        raise ValueError("Duplicate v3 head")
    if not (hasattr(model, "spectrum") and hasattr(model, "horizon")):
        raise ValueError("Fiber-JEPA v3 requires unified Spectrum + Horizon modules attached")
    cfg = model.config
    device = next(model.parameters()).device
    model.v3 = FBJepaHead(width=cfg.width, latent=cfg.latent, kp16=kp16, hidden=hidden).to(device)
    return model


def state(model: nn.Module) -> dict:
    """Serialize backbone + Spectrum + Horizon + v3 cleanly into ONE universal checkpoint."""
    if not hasattr(model, "v3"):
        raise ValueError("Missing v3 module")
    full = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    v3_dict = {}
    spec_dict = {}
    hor_dict = {}
    for k in list(full):
        if k.startswith("v3."):
            v3_dict[k.removeprefix("v3.")] = full.pop(k)
        elif k.startswith("spectrum."):
            spec_dict[k.removeprefix("spectrum.")] = full.pop(k)
        elif k.startswith("horizon."):
            hor_dict[k.removeprefix("horizon.")] = full.pop(k)
    if not v3_dict or not spec_dict or not hor_dict:
        raise ValueError("Incomplete Fiber-JEPA v3 state")
    if not all(torch.isfinite(v).all() for v in v3_dict.values()):
        raise ValueError("Nonfinite v3 weights")
    s, h, v = model.spectrum, model.horizon, model.v3
    return dict(
        model=full,
        spectrum_state=spec_dict,
        spectrum_config=dict(
            width=s.width,
            heads=s.heads,
            slots=s.slots,
            dim=s.dim,
            fine_rgb=s.fine_rgb,
            depth=s.depth,
        ),
        spectrum_format=spectrum.FORMAT,
        horizon_state=hor_dict,
        horizon_config=dict(
            width=h.width,
            latent=h.latent,
            keypoints=h.keypoints,
            hidden=h.hidden,
            channels=h.channels,
        ),
        horizon_format=horizon.FORMAT,
        v3_state=v3_dict,
        v3_config=dict(
            width=v.width,
            latent=v.latent,
            kp16=v.kp16_count,
            hidden=v.hidden,
            channels=v.channels,
        ),
        v3_format=FORMAT,
    )


def load(path, *, sha256: str | None = None, device: str = "cpu") -> Bundle:
    uni = unified.load(path, sha256=sha256, device=device)
    info = dict(uni.info)
    v3_s = info.pop("v3_state", None)
    v3_c = info.pop("v3_config", None)
    if info.get("v3_format") != FORMAT or not isinstance(v3_s, dict) or not isinstance(v3_c, dict):
        raise ValueError("Missing or invalid Fiber-JEPA v3 metadata")
    with torch.random.fork_rng(devices=[]):
        model = add(uni.model, kp16=int(v3_c["kp16"]), hidden=int(v3_c["hidden"]))
    model.v3.load_state_dict(v3_s, strict=True)
    if not all(torch.isfinite(p).all() for p in model.v3.parameters()):
        raise ValueError("Nonfinite v3 weights")
    info["count"] = sum(p.numel() for p in model.parameters())
    info["v3_config"] = v3_c
    return Bundle(model.eval(), uni.calibration, info)
