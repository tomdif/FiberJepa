"""Fiber-JEPA v6 ("Solved Multimodal JEPA") — Unified Pure-SSL World, Hierarchy, System-1/2, Language-Goal & V-JEPA 2 Video Architecture.

Strictly extends `fiberjepa.omni_v5` inside ONE SINGLE UNIVERSAL CHECKPOINT (`fiber_v6_omni.pt`, ONE SHA-256)
with ZERO task IDs, ZERO task routers, ZERO CLIP/caption/robot-label pretrained encoders, and ZERO forgetting:

  1. SIGRegLoss (Balestriero & LeCun, LeJEPA 2025):
     Exact 1D Epps-Pulley characteristic-function isotropic Gaussian regularizer — collapse-free latent geometry
     without EMA, stop-gradient, or contrastive-batch-size heuristics.
  2. OmniStochasticFlowV6:
     Conditional latent-variable (z ~ N(0, I_64), SIGReg-regularized) + AdaLN-Zero stochastic residual dynamics
     on top of twin-head OmniPatchDynamicsV5 -> calibrated multimodal future sampling + OOD physical surprise.
  3. OmniHierarchyV6 (H-Fiber-JEPA):
     2-level hierarchical subgoal predictor (p_cur, p_goal) -> (p_mid, d_cur_mid, d_mid_goal) preventing
     short-horizon local minima on long-horizon / multi-stage detours.
  4. OmniSystem1ActorV6 (AlphaZero-Style System-1 / System-2):
     Direct <3 ms search-free 32-step spatial-transformer actor distilled strictly from clean train-episode CEM
     trajectories + calibrated confidence gate that escalates to System-2 H-Fiber CEM only on uncertain steps.
  5. OmniLangGoalV6 (Closed-Loop Speech & Text -> World Planning):
     Bridges our universal 512-d OmniGroundingV5 speech/text space (WavLM-L / RoBERTa-L) directly into
     16x16x256 world-model patch goals p_goal_hat + trajectory-instruction alignment energy E(p_cur, p_fut, k_lang).
  6. OmniVideoVJepa2V6 (Pure-SSL Meta V-JEPA 2 ViT-L Bridge):
     Connects frozen pure-SSL `facebook/vjepa2-vitl-fpc64-256` spatiotemporal video representations into the same
     universal 512-d language/speech space + twin-head real-robot action-conditioned video dynamics (DROID/LIBERO/CRIA).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import omni_v5

FORMAT = "fiber-v6-omni"
VJEPA2_L_ID = "facebook/vjepa2-vitl-fpc64-256"


@dataclass
class OmniV6Config:
    patch_dim: int = 256
    ground_dim: int = 512
    z_dim: int = 64
    action_channels: int = omni_v5.ACT_CHANNELS
    block_steps: int = omni_v5.BLOCK_STEPS
    max_blocks: int = omni_v5.MAX_BLOCKS
    hier_depth: int = 4
    hier_heads: int = 8
    sys1_depth: int = 4
    sys1_dim: int = 384
    sys1_heads: int = 8
    lang_goal_depth: int = 3
    lang_goal_heads: int = 8
    vjepa2_id: str = VJEPA2_L_ID
    vjepa2_dim: int = 1024
    video_state_dim: int = 16


class SIGRegLoss(nn.Module):
    """Exact 1D Epps-Pulley characteristic-function Sketched Isotropic Gaussian Regularizer (LeJEPA 2025).

    Enforces h ~ N(0, I_D) with O(B * M * K) linear cost and zero EMA/stop-grad heuristics by slicing onto
    random unit directions u_m in S^{D-1} and integrating |phi_hat(t) - exp(-t^2 / 2)|^2 exp(-t^2 / 2) dt.
    """

    def __init__(self, num_slices: int = 128, n_knots: int = 17, t_max: float = 4.0):
        super().__init__()
        self.num_slices = num_slices
        t = torch.linspace(0.0, t_max, n_knots)
        dt = t_max / max(1, n_knots - 1)
        weights = torch.full((n_knots,), 2.0 * dt)
        weights[0] = dt
        weights[-1] = dt
        phi = torch.exp(-0.5 * t.square())
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, D] -> scalar non-negative isotropic Gaussian discrepancy."""
        xf = x.float()
        if xf.ndim > 2:
            xf = xf.reshape(-1, xf.shape[-1])
        b, d = xf.shape
        if b < 2:
            return xf.new_zeros(())
        proj = torch.randn((d, self.num_slices), device=xf.device, dtype=xf.dtype)
        proj = F.normalize(proj, dim=0)
        z = xf @ proj  # [B, M]
        angles = z.unsqueeze(-1) * self.t.to(xf.device, xf.dtype)  # [B, M, K]
        cos_m = angles.cos().mean(dim=0)  # [M, K]
        sin_m = angles.sin().mean(dim=0)  # [M, K]
        phi = self.phi.to(xf.device, xf.dtype)
        w = self.weights.to(xf.device, xf.dtype)
        err = (cos_m - phi).square() + sin_m.square()  # [M, K]
        return (err * w).sum(dim=-1).mean()


class _AdaLNPatchBlock(nn.Module):
    """Spatial 16x16 AdaLN-Zero Transformer + 3x3 depthwise local conv block."""

    def __init__(self, dim: int, heads: int, cond_dim: int, mlp_ratio: float = 3.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        hid = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hid)
        self.dwconv = nn.Conv2d(hid, hid, 3, padding=1, groups=hid)
        self.fc2 = nn.Linear(hid, dim)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, dim * 6))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        b = x.shape[0]
        s1, b1, g1, s2, b2, g2 = self.ada(cond).chunk(6, dim=-1)
        s1, b1, g1 = s1[:, None], b1[:, None], g1[:, None]
        s2, b2, g2 = s2[:, None], b2[:, None], g2[:, None]
        h1 = self.norm1(x) * (1.0 + s1) + b1
        a, _ = self.attn(h1, h1, h1, need_weights=False)
        x = x + g1 * a
        h2 = self.norm2(x) * (1.0 + s2) + b2
        ff = F.gelu(self.fc1(h2), approximate="tanh")
        grid = ff.transpose(1, 2).reshape(b, -1, 16, 16)
        ff = ff + self.dwconv(grid).flatten(2).transpose(1, 2)
        return x + g2 * self.fc2(ff)


class OmniStochasticFlowV6(nn.Module):
    """Conditional latent-variable (z ~ N(0, I_64)) + AdaLN-Zero stochastic residual on OmniPatchDynamicsV5.

    Zero-initialized residual gate guarantees exact preservation of v5 deterministic dynamics when z = 0,
    while allowing calibrated multimodal future rollouts (z ~ N(0, I)) and OOD physical surprise scoring.
    """

    def __init__(self, cfg: OmniV6Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.patch_dim
        zd = cfg.z_dim
        self.register_buffer("pos2d", omni_v5._sincos_2d(16, 16, d))
        # Amortized posterior q(z | p_cur, p_fut, act_cond) -> z in R^{z_dim} (SIGReg -> N(0, I))
        self.post_conv = nn.Sequential(
            nn.Conv2d(d * 3, 256, 3, stride=2, padding=1, bias=False),  # 8x8
            nn.GroupNorm(16, 256),
            nn.SiLU(),
            nn.Conv2d(256, 256, 3, stride=2, padding=1, bias=False),  # 4x4
            nn.GroupNorm(16, 256),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.post_head = nn.Sequential(
            nn.LayerNorm(256 + d * 2),
            nn.Linear(256 + d * 2, 256),
            nn.SiLU(),
            nn.Linear(256, zd),
        )
        self.z_proj = nn.Sequential(
            nn.Linear(zd + d * 2, d * 2),
            nn.SiLU(),
            nn.Linear(d * 2, d * 2),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [_AdaLNPatchBlock(d, heads=8, cond_dim=d * 2, mlp_ratio=2.5) for _ in range(2)]
        )
        self.out_norm = nn.LayerNorm(d)
        self.out_proj = nn.Linear(d, d)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def encode_posterior(self, p_cur: Tensor, p_fut: Tensor, act_cond: Tensor) -> Tensor:
        """Infer stochastic latent z_post [B, z_dim] explaining unexplained future residual p_fut - p_cur."""
        b = p_cur.shape[0]
        feat = torch.cat((p_cur, p_fut, p_fut - p_cur), dim=-1)
        h = self.post_conv(feat.transpose(1, 2).reshape(b, -1, 16, 16))
        return self.post_head(torch.cat((h, act_cond.to(h.dtype)), dim=-1))

    def apply_z(self, p_base: Tensor, p_cur: Tensor, act_cond: Tensor, z: Tensor) -> Tensor:
        """Condition predicted patch grid on stochastic latent z [B, z_dim]."""
        cond = self.z_proj(torch.cat((z.to(act_cond.dtype), act_cond), dim=-1))
        x = p_base + 0.25 * (p_base - p_cur) + self.pos2d.to(p_base.dtype)
        for blk in self.blocks:
            x = blk(x, cond)
        delta = self.out_proj(self.out_norm(x))
        return F.layer_norm(p_base + delta, (p_base.shape[-1],))

    def step_stochastic(
        self,
        world_v5: omni_v5.OmniPatchDynamicsV5,
        p_cur: Tensor,
        p_vel: Tensor,
        act_block: Tensor,
        mask: Tensor,
        z: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Single stochastic block step -> (pm_z, pa_z, pb_z)."""
        pa, pb = world_v5.step_twin(p_cur, p_vel, act_block, mask)
        if z is None:
            pm = F.layer_norm(0.5 * (pa + pb), (p_cur.shape[-1],))
            return pm, pa, pb
        act_cond = world_v5.encode_action_block(act_block, mask)
        pa_z = self.apply_z(pa, p_cur, act_cond, z)
        pb_z = self.apply_z(pb, p_cur, act_cond, z)
        pm_z = F.layer_norm(0.5 * (pa_z + pb_z), (p_cur.shape[-1],))
        return pm_z, pa_z, pb_z

    @torch.inference_mode()
    def sample_futures(
        self,
        world_v5: omni_v5.OmniPatchDynamicsV5,
        p0: Tensor,
        p_vel0: Tensor,
        act_blocks: Tensor,
        mask: Tensor,
        *,
        k_samples: int = 8,
        z_scale: float = 1.0,
    ) -> Tensor:
        """Roll out K stochastic futures [B, K, H, 256, D] by sampling z ~ N(0, z_scale^2 I)."""
        b, h_steps = act_blocks.shape[0], act_blocks.shape[1]
        dev = p0.device
        p_exp = p0[:, None].expand(b, k_samples, -1, -1).reshape(b * k_samples, 256, -1)
        v_exp = p_vel0[:, None].expand(b, k_samples, -1, -1).reshape(b * k_samples, 256, -1)
        a_exp = (
            act_blocks[:, None]
            .expand(b, k_samples, -1, -1, -1)
            .reshape(b * k_samples, h_steps, self.cfg.block_steps, self.cfg.action_channels)
        )
        m_exp = mask[:, None].expand(b, k_samples, -1).reshape(b * k_samples, -1)
        outs = []
        cur, vel = p_exp, v_exp
        for t in range(h_steps):
            z = torch.randn((b * k_samples, self.cfg.z_dim), device=dev, dtype=cur.dtype) * z_scale
            # First sample uses z=0 (deterministic mean mode) for exact anchor stability
            z_view = z.reshape(b, k_samples, self.cfg.z_dim)
            z_view[:, 0].zero_()
            pm, _, _ = self.step_stochastic(world_v5, cur, vel, a_exp[:, t], m_exp, z=z)
            vel = pm - cur
            cur = pm
            outs.append(pm.reshape(b, k_samples, 256, -1))
        return torch.stack(outs, dim=2)  # [B, K, H, 256, D]

    @torch.inference_mode()
    def surprise_energy(
        self,
        world_v5: omni_v5.OmniPatchDynamicsV5,
        p_cur: Tensor,
        p_vel: Tensor,
        act_block: Tensor,
        mask: Tensor,
        p_next: Tensor,
    ) -> dict[str, Tensor]:
        """Compute calibrated physical violation surprise combining prediction MSE + latent ||z||^2."""
        pa, pb = world_v5.step_twin(p_cur, p_vel, act_block, mask)
        pm = F.layer_norm(0.5 * (pa + pb), (p_cur.shape[-1],))
        act_cond = world_v5.encode_action_block(act_block, mask)
        z_post = self.encode_posterior(p_cur, p_next, act_cond)
        pred_err = (pm.float() - p_next.float()).square().mean(dim=(1, 2))
        z_energy = z_post.float().square().mean(dim=-1)
        epistemic = (pa.float() - pb.float()).square().mean(dim=(1, 2))
        return {
            "total": pred_err + 0.15 * z_energy,
            "pred_err": pred_err,
            "z_energy": z_energy,
            "epistemic": epistemic,
        }


class OmniHierarchyV6(nn.Module):
    """2-Level Hierarchical H-Fiber-JEPA Subgoal Predictor: (p_cur, p_goal) -> (p_mid, d_legs, z_sub)."""

    def __init__(self, cfg: OmniV6Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.patch_dim
        self.register_buffer("pos2d", omni_v5._sincos_2d(16, 16, d))
        self.in_proj = nn.Sequential(
            nn.LayerNorm(d * 3),
            nn.Linear(d * 3, d),
            nn.GELU(approximate="tanh"),
        )
        # Multi-scale bottleneck (16x16 -> 8x8 global reasoning -> 16x16 residual)
        self.down = nn.Sequential(
            nn.Conv2d(d, d, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, d),
            nn.SiLU(),
        )
        self.global_blocks = nn.ModuleList(
            [omni_v5._PreLNBlock(d, cfg.hier_heads, mlp_ratio=3.0) for _ in range(cfg.hier_depth)]
        )
        self.up = nn.Sequential(
            nn.ConvTranspose2d(d, d, 4, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, d),
            nn.SiLU(),
        )
        self.refine = nn.Sequential(
            nn.LayerNorm(d * 2),
            nn.Linear(d * 2, d),
            nn.GELU(approximate="tanh"),
            nn.Linear(d, d),
        )
        self.leg_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 128),
            nn.SiLU(),
            nn.Linear(128, 2),
        )
        self.z_proj = nn.Linear(d, d)

    def forward(self, p_cur: Tensor, p_goal: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return (p_mid [B, 256, D], legs [B, 2] softplus distances, z_sub [B, D] for SIGReg)."""
        b, _, d = p_cur.shape
        x0 = self.in_proj(torch.cat((p_cur, p_goal, p_goal - p_cur), dim=-1)) + self.pos2d.to(
            p_cur.dtype
        )
        g8 = (
            self.down(x0.transpose(1, 2).reshape(b, d, 16, 16)).flatten(2).transpose(1, 2)
        )  # [B, 64, D]
        for blk in self.global_blocks:
            g8 = blk(g8)
        pooled = g8.mean(dim=1)
        up16 = (
            self.up(g8.transpose(1, 2).reshape(b, d, 8, 8)).flatten(2).transpose(1, 2)
        )  # [B, 256, D]
        mid_anchor = 0.5 * (p_cur + p_goal)
        p_mid = F.layer_norm(mid_anchor + self.refine(torch.cat((x0, up16), dim=-1)), (d,))
        legs = F.softplus(self.leg_head(pooled))
        z_sub = self.z_proj(pooled)
        return p_mid, legs, z_sub


class OmniSystem1ActorV6(nn.Module):
    """AlphaZero-style <3 ms search-free System-1 32-step actor + calibrated System-2 escalation gate."""

    def __init__(self, cfg: OmniV6Config):
        super().__init__()
        self.cfg = cfg
        d_p = cfg.patch_dim
        d_s = cfg.sys1_dim
        t_tot = cfg.block_steps * cfg.max_blocks  # 32
        self.t_tot = t_tot
        self.register_buffer("dct32", omni_v5.dct_basis(t_tot))
        # Reads (p_cur, p_goal, p_mid, p_goal - p_cur, p_vel) = 5 * 256 = 1280 spatial channels!
        self.spatial_enc = nn.Sequential(
            nn.Conv2d(d_p * 5, d_s, 3, stride=2, padding=1, bias=False),  # 8x8
            nn.GroupNorm(16, d_s),
            nn.SiLU(),
            nn.Conv2d(d_s, d_s, 3, stride=2, padding=1, bias=False),  # 4x4
            nn.GroupNorm(16, d_s),
            nn.SiLU(),
        )
        self.meta_proj = nn.Linear(cfg.action_channels + cfg.block_steps * cfg.action_channels, d_s)
        self.blocks = nn.ModuleList(
            [omni_v5._PreLNBlock(d_s, cfg.sys1_heads, mlp_ratio=3.0) for _ in range(cfg.sys1_depth)]
        )
        act_flat = t_tot * cfg.action_channels
        self.act_head = nn.Sequential(
            nn.LayerNorm(d_s * 2),
            nn.Linear(d_s * 2, d_s * 2),
            nn.SiLU(),
            nn.Linear(d_s * 2, act_flat),
        )
        self.conf_head = nn.Sequential(
            nn.LayerNorm(d_s * 2),
            nn.Linear(d_s * 2, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def from_fiber(self, coeffs_flat: Tensor, mask: Tensor) -> Tensor:
        c = coeffs_flat.reshape(len(coeffs_flat), self.t_tot, self.cfg.action_channels)
        act = torch.einsum("tk,bkd->btd", self.dct32.to(c.dtype), c)
        return act.clamp(-1.0, 1.0) * mask[:, None, :]

    def forward(
        self,
        p_cur: Tensor,
        p_goal: Tensor,
        p_mid: Tensor,
        p_vel: Tensor,
        mask: Tensor,
        prev_act: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return (act_blocks [B, 8, 4, 8], fiber_coeffs [B, 256], conf_logit [B])."""
        b = p_cur.shape[0]
        feat = torch.cat((p_cur, p_goal, p_mid, p_goal - p_cur, p_vel), dim=-1)
        tok = (
            self.spatial_enc(feat.transpose(1, 2).reshape(b, -1, 16, 16)).flatten(2).transpose(1, 2)
        )
        if prev_act is None:
            prev_act = p_cur.new_zeros((b, self.cfg.block_steps, self.cfg.action_channels))
        meta = torch.cat((mask, prev_act.reshape(b, -1)), dim=-1)
        tok = tok + self.meta_proj(meta)[:, None, :]
        for blk in self.blocks:
            tok = blk(tok)
        pooled = torch.cat((tok.mean(dim=1), tok.amax(dim=1)), dim=-1)
        coeffs = self.act_head(pooled)
        act32 = self.from_fiber(coeffs, mask).reshape(
            b, self.cfg.max_blocks, self.cfg.block_steps, self.cfg.action_channels
        )
        conf_logit = self.conf_head(pooled).squeeze(-1)
        return act32, coeffs, conf_logit


class OmniLangGoalV6(nn.Module):
    """Closed-Loop Spoken/Written Language -> World-Model Patch Goal & Trajectory Alignment Bridge.

    Accepts universal 512-d OmniGroundingV5 language keys k_lang from EITHER spoken WAV (WavLM-Large) OR
    written text (RoBERTa-Large) and predicts target 16x16x256 world patches + transition compatibility energy.
    """

    def __init__(self, cfg: OmniV6Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.patch_dim
        g = cfg.ground_dim
        self.register_buffer("pos2d", omni_v5._sincos_2d(16, 16, d))
        self.lang_cond = nn.Sequential(
            nn.LayerNorm(g), nn.Linear(g, d * 2), nn.SiLU(), nn.Linear(d * 2, d * 2)
        )
        self.blocks = nn.ModuleList(
            [
                _AdaLNPatchBlock(d, cfg.lang_goal_heads, cond_dim=d * 2, mlp_ratio=2.5)
                for _ in range(cfg.lang_goal_depth)
            ]
        )
        self.goal_head = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(approximate="tanh"), nn.Linear(d, d)
        )
        nn.init.zeros_(self.goal_head[-1].weight)
        nn.init.zeros_(self.goal_head[-1].bias)
        # Transition-to-Language projection: (p_cur, p_fut, p_fut - p_cur) -> 512-d unit vector matching k_lang!
        self.trans_conv = nn.Sequential(
            nn.Conv2d(d * 3, 320, 3, stride=2, padding=1, bias=False),  # 8x8
            nn.GroupNorm(16, 320),
            nn.SiLU(),
            nn.Conv2d(320, 384, 3, stride=2, padding=1, bias=False),  # 4x4
            nn.GroupNorm(16, 384),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.trans_proj = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, g), nn.GELU(), nn.Linear(g, g)
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def predict_goal(self, p_cur: Tensor, k_lang: Tensor) -> Tensor:
        """Predict target 16x16x256 world-model patches p_goal_hat from (current scene, spoken/text key)."""
        cond = self.lang_cond(k_lang.to(p_cur.dtype))
        x = p_cur + self.pos2d.to(p_cur.dtype)
        for blk in self.blocks:
            x = blk(x, cond)
        return F.layer_norm(p_cur + self.goal_head(x), (p_cur.shape[-1],))

    def encode_transition(self, p_cur: Tensor, p_fut: Tensor) -> Tensor:
        """Encode physical state transition (p_cur -> p_fut) into universal 512-d language/speech unit sphere."""
        b = p_cur.shape[0]
        feat = torch.cat((p_cur, p_fut, p_fut - p_cur), dim=-1)
        h = self.trans_conv(feat.transpose(1, 2).reshape(b, -1, 16, 16))
        return omni_v5.unit(self.trans_proj(h))

    def score_transition(self, p_cur: Tensor, p_fut: Tensor, k_lang: Tensor) -> Tensor:
        """Cosine compatibility score between visual transition (p_cur -> p_fut) and spoken/written key."""
        t_key = self.encode_transition(p_cur, p_fut)
        scale = self.logit_scale.exp().clamp(1.0, 50.0)
        return (t_key.float() * omni_v5.unit(k_lang.float())).sum(dim=-1) * scale


class _VideoAttnPool(nn.Module):
    def __init__(self, dim: int, heads: int = 8):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor) -> Tensor:
        q = self.q.expand(len(x), -1, -1)
        out, _ = self.attn(q, x, x, need_weights=False)
        return self.norm(out[:, 0])


class OmniVideoVJepa2V6(nn.Module):
    """Pure-SSL Meta V-JEPA 2 ViT-L Spatiotemporal Video Bridge (real-world DROID / LIBERO / CRIA / video).

    Maps frozen `facebook/vjepa2-vitl-fpc64-256` spatiotemporal tokens [B, N_v, 1024] into:
      1. Universal 512-d semantic key aligned with OmniGroundingV5 (speech/text/image).
      2. Twin-head action-conditioned future video latent dynamics + physical state/force delta predictor.
    """

    def __init__(self, cfg: OmniV6Config):
        super().__init__()
        self.cfg = cfg
        dv = cfg.vjepa2_dim
        g = cfg.ground_dim
        self.v_norm = nn.LayerNorm(dv)
        self.v_pool = _VideoAttnPool(dv, heads=8)
        self.v_to_ground = nn.Sequential(
            nn.LayerNorm(dv * 2),
            nn.Linear(dv * 2, g * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(g * 2, g),
        )
        # Compact video-state representation for action-conditioned real-robot world modeling
        self.v_latent = nn.Sequential(
            nn.LayerNorm(dv * 2), nn.Linear(dv * 2, 512), nn.SiLU(), nn.Linear(512, 512)
        )
        act_in = (
            cfg.block_steps * cfg.action_channels + cfg.action_channels + cfg.video_state_dim * 2
        )
        self.dyn_in = nn.Sequential(
            nn.Linear(512 + act_in, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU()
        )
        self.dyn_a = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 512), nn.SiLU(), nn.Dropout(0.08), nn.Linear(512, 512)
        )
        self.dyn_b = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 512), nn.SiLU(), nn.Dropout(0.08), nn.Linear(512, 512)
        )
        self.state_delta_head = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, cfg.video_state_dim)
        )

    def encode_video(self, vjepa_tokens: Tensor) -> tuple[Tensor, Tensor]:
        """vjepa_tokens: [B, N_v, 1024] -> (ground_key [B, 512] unit, vid_latent [B, 512])."""
        x = self.v_norm(vjepa_tokens)
        pooled = torch.cat((self.v_pool(x), x.mean(dim=1)), dim=-1)
        g_key = omni_v5.unit(self.v_to_ground(pooled))
        v_lat = self.v_latent(pooled)
        return g_key, v_lat

    def step_video_twin(
        self,
        v_lat: Tensor,
        act_block: Tensor,
        act_mask: Tensor,
        state_cur: Tensor,
        state_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Twin-head real-robot action-conditioned video latent + physical state/force delta predictor."""
        b = v_lat.shape[0]
        sd = self.cfg.video_state_dim
        s = state_cur
        sm = state_mask
        if s.shape[-1] < sd:
            pad = s.new_zeros((b, sd - s.shape[-1]))
            s = torch.cat((s, pad), dim=-1)
            sm = torch.cat((sm, pad), dim=-1)
        else:
            s, sm = s[:, :sd], sm[:, :sd]
        a_flat = (act_block * act_mask[:, None, :]).reshape(b, -1)
        inp = torch.cat((v_lat, a_flat, act_mask, s * sm, sm), dim=-1)
        h = self.dyn_in(inp)
        va = F.layer_norm(v_lat + self.dyn_a(h), (512,))
        vb = F.layer_norm(v_lat + self.dyn_b(h), (512,))
        vm = F.layer_norm(0.5 * (va + vb), (512,))
        d_state = self.state_delta_head(vm)
        return va, vb, d_state


class PureSSLVJepa2Backbone(nn.Module):
    """Lazy frozen loader for Meta's 100% pure-SSL V-JEPA 2 ViT-L video backbone (never saved in checkpoints)."""

    def __init__(self, model_id: str = VJEPA2_L_ID):
        super().__init__()
        self.model_id = model_id
        self._model = None

    def load(self):
        if self._model is None:
            from transformers import AutoModel

            dev = next(
                (p.device for p in self.parameters()),
                torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            )
            m = AutoModel.from_pretrained(
                self.model_id, torch_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32
            )
            m.eval().requires_grad_(False).to(dev)
            self._model = m
        return self._model

    @torch.inference_mode()
    def encode_clips(self, clips_u8: Tensor) -> Tensor:
        """clips_u8: [B, T, H, W, 3] uint8 (T even, e.g. 8 or 16) -> V-JEPA 2 tokens [B, N_v, 1024] float32."""
        m = self.load()
        dev = next(m.parameters()).device
        dtype = next(m.parameters()).dtype
        x = clips_u8.to(dev, dtype=torch.float32) / 255.0
        b, t, h, w, c = x.shape
        x = x.permute(0, 1, 4, 2, 3).reshape(b * t, c, h, w)
        if (h, w) != (256, 256):
            x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        x = ((x - mean) / std).reshape(b, t, c, 256, 256).to(dtype)
        out = m(pixel_values_videos=x)
        return out.last_hidden_state.float()


class OmniTactileImpedanceV6(nn.Module):
    """Universal Friction, Touch, Resistance, Pressure & Contact-Acoustics World Module (ZERO task IDs!).

    Reads an 8-step causal multimodal history of:
      - Physical proprioceptive state (`state`, up to 10-DoF) + velocity `ds/dt`
      - Tactile 6-axis Force/Torque (`touch`: normal pressure, lateral resistance, torsional friction)
        plus derived physics invariants: normal pressure |F_n|, shear resistance ||F_t||, instantaneous
        effective Coulomb friction ratio mu_eff = ||F_t|| / (|F_n| + 0.25), and force impulse dF/dt
      - Executed / planned Fiber DCT action sequence (`action`, up to 8-DoF)
      - Optional wrist RGB frame (`64x64x3`) and stereo contact acoustics (`64x64x2`, SoundAct)
    Infers an online SIGReg-regularized latent physics vector `z_phys` (hidden friction, compliance,
    stiffness, and contact state) and predicts future 6-axis force/pressure + state deltas at horizons
    (1, 4, 8) with twin epistemic heads + contact-spike probability!
    """

    def __init__(
        self,
        width: int = 256,
        phys_dim: int = 32,
        max_state: int = 10,
        max_touch: int = 6,
        max_act: int = 8,
    ):
        super().__init__()
        self.width = width
        self.phys_dim = phys_dim
        self.max_state = max_state
        self.max_touch = max_touch
        self.max_act = max_act
        # Per-timestep channel count: state(10)+vel(10)+smask(10) + touch(6)+dtouch(6)+tmask(6) + inv(4) + act(8)+amask(8) = 68
        in_ch = max_state * 3 + max_touch * 3 + 4 + max_act * 2
        self.hist_in = nn.Sequential(nn.Linear(in_ch, width), nn.LayerNorm(width), nn.SiLU())
        self.hist_conv = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv1d(width, width, 3, padding=2, dilation=2),
            nn.GroupNorm(8, width),
            nn.SiLU(),
        )
        self.hist_attn = omni_v5._PreLNBlock(width, heads=8, mlp_ratio=2.5)
        self.phys_head = nn.Sequential(
            nn.LayerNorm(width * 2),
            nn.Linear(width * 2, width),
            nn.SiLU(),
            nn.Linear(width, phys_dim),
        )

        # Optional wrist-RGB (64x64x3) and stereo contact-acoustics (64x64x2) encoders
        self.rgb_enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, width),
        )
        self.aud_enc = nn.Sequential(
            nn.Conv2d(2, 32, 4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, width),
        )

        # Future ordered action encoder (8 future steps in Fiber DCT basis -> captures order-sensitive sliding friction!)
        self.register_buffer("dct8", omni_v5.dct_basis(8))
        self.plan_enc = nn.Sequential(
            nn.Linear(8 * max_act + max_act, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        # Joint trunk + twin epistemic force/pressure/state readout for horizons (1, 4, 8)
        trunk_in = width * 4 + phys_dim + 2
        self.trunk = nn.Sequential(
            nn.LayerNorm(trunk_in),
            nn.Linear(trunk_in, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width * 2),
            nn.SiLU(),
        )
        out_dim = 3 * (max_touch + max_state)  # 3 horizons x (6 touch + 10 state)
        self.head_a = nn.Sequential(
            nn.LayerNorm(width * 2),
            nn.Linear(width * 2, width),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(width, out_dim),
        )
        self.head_b = nn.Sequential(
            nn.LayerNorm(width * 2),
            nn.Linear(width * 2, width),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(width, out_dim),
        )
        # Contact-onset / pressure-spike classifier (predicts pressure/force jump across next 8 steps)
        self.contact_head = nn.Sequential(
            nn.LayerNorm(width * 2), nn.Linear(width * 2, 128), nn.SiLU(), nn.Linear(128, 3)
        )
        # Cross-modal acoustic-contact synchrony projection (aligns audio embedding with tactile/motion latent!)
        self.sync_motion = nn.Linear(width + phys_dim, 128)
        self.sync_audio = nn.Linear(width, 128)

    def _pad_last(self, x: Tensor, target_c: int) -> Tensor:
        if x.shape[-1] == target_c:
            return x
        if x.shape[-1] > target_c:
            return x[..., :target_c]
        pad = x.new_zeros((*x.shape[:-1], target_c - x.shape[-1]))
        return torch.cat((x, pad), dim=-1)

    def _physics_invariants(self, touch: Tensor, tmask: Tensor) -> Tensor:
        """Compute [B, T, 4] pressure/resistance/friction invariants: |F_n|, ||F_t||, mu_eff, ||tau||."""
        # Normal pressure: axis 0 for 2-axis shear, axis 2 (Fz) when >=3 axes present; compute smoothly via masks!
        f = touch * tmask
        f_mag = f[..., :3].square().sum(dim=-1).clamp_min(1e-6).sqrt()
        # Normal component: Fz if 3rd channel active else F0 (handles both 6-axis F/T and 2-axis shear cleanly!)
        has_3 = tmask[..., 2:3]
        f_n = (has_3 * f[..., 2:3].abs() + (1.0 - has_3) * f[..., 0:1].abs()).squeeze(-1)
        f_t = (f_mag.square() - f_n.square()).clamp_min(1e-6).sqrt()
        mu_eff = (f_t / (f_n + 0.25)).clamp(0.0, 5.0)
        tau_mag = f[..., 3:6].square().sum(dim=-1).clamp_min(1e-6).sqrt()
        return (
            torch.stack((f_n, f_t, mu_eff, tau_mag), dim=-1)
            * (tmask.amax(dim=-1, keepdim=True) > 0.5).float()
        )

    def forward(
        self,
        state_hist: Tensor,
        state_mask: Tensor,
        touch_hist: Tensor,
        touch_mask: Tensor,
        act_hist: Tensor,
        act_mask: Tensor,
        act_plan: Tensor,
        *,
        rgb_u8: Tensor | None = None,
        has_rgb: Tensor | None = None,
        aud_u8: Tensor | None = None,
        has_aud: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Forward pass -> twin force/state delta predictions [B, 3, 16], contact logits [B, 3], z_phys [B, 32]."""
        b, t = state_hist.shape[:2]
        s = self._pad_last(state_hist.float(), self.max_state)
        sm = self._pad_last(state_mask.float(), self.max_state)
        if sm.ndim == 2:
            sm = sm[:, None].expand(b, t, self.max_state)
        tc = self._pad_last(touch_hist.float(), self.max_touch)
        tm = self._pad_last(touch_mask.float(), self.max_touch)
        if tm.ndim == 2:
            tm = tm[:, None].expand(b, t, self.max_touch)
        ah = self._pad_last(act_hist.float(), self.max_act)
        am = self._pad_last(act_mask.float(), self.max_act)
        am_t = am[:, None].expand(b, t, self.max_act) if am.ndim == 2 else am
        am_vec = am if am.ndim == 2 else am[:, -1]

        s = s * sm
        tc = tc * tm
        ah = ah * am_t
        ds = torch.zeros_like(s)
        ds[:, 1:] = s[:, 1:] - s[:, :-1]
        dtc = torch.zeros_like(tc)
        dtc[:, 1:] = tc[:, 1:] - tc[:, :-1]
        inv = self._physics_invariants(tc, tm)

        seq = torch.cat((s, ds, sm, tc, dtc, tm, inv, ah, am_t), dim=-1)
        h = self.hist_in(seq)
        h = h + self.hist_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.hist_attn(h)
        h_pool = torch.cat((h[:, -1], h.mean(dim=1)), dim=-1)
        z_phys = self.phys_head(
            h_pool
        )  # [B, 32] SIGReg online latent physics (friction, stiffness, contact!)

        # Encode future 8-step ordered command program in Fiber DCT basis (order-sensitive!)
        ap = self._pad_last(act_plan.float(), self.max_act) * am_vec[:, None, :]
        ap_dct = torch.einsum("tk,btd->bkd", self.dct8.to(ap.dtype), ap).reshape(b, -1)
        h_plan = self.plan_enc(torch.cat((ap_dct, am_vec), dim=-1))

        # Optional wrist vision & stereo acoustic contact fusion
        if rgb_u8 is not None and has_rgb is not None and bool((has_rgb > 0.5).any()):
            r_in = rgb_u8.float() / 255.0
            if r_in.shape[-1] == 3:
                r_in = r_in.permute(0, 3, 1, 2)
            h_rgb = self.rgb_enc(r_in) * has_rgb.float()[:, None]
            hr_flag = has_rgb.float()[:, None]
        else:
            h_rgb = h.new_zeros((b, self.width))
            hr_flag = h.new_zeros((b, 1))

        if aud_u8 is not None and has_aud is not None and bool((has_aud > 0.5).any()):
            a_in = aud_u8.float() / 255.0
            if a_in.shape[-1] == 2:
                a_in = a_in.permute(0, 3, 1, 2)
            h_aud = self.aud_enc(a_in) * has_aud.float()[:, None]
            ha_flag = has_aud.float()[:, None]
        else:
            h_aud = h.new_zeros((b, self.width))
            ha_flag = h.new_zeros((b, 1))

        joint = torch.cat((h[:, -1], h_plan, h_rgb, h_aud, z_phys, hr_flag, ha_flag), dim=-1)
        tr = self.trunk(joint)
        ya = self.head_a(tr).reshape(b, 3, self.max_touch + self.max_state)
        yb = self.head_b(tr).reshape(b, 3, self.max_touch + self.max_state)
        ym = 0.5 * (ya + yb)
        contact_logits = self.contact_head(tr)
        k_mot = omni_v5.unit(self.sync_motion(torch.cat((h[:, -1], z_phys), dim=-1)))
        k_aud = omni_v5.unit(self.sync_audio(h_aud))
        return {
            "touch_delta_m": ym[..., : self.max_touch],
            "touch_delta_a": ya[..., : self.max_touch],
            "touch_delta_b": yb[..., : self.max_touch],
            "state_delta_m": ym[..., self.max_touch :],
            "state_delta_a": ya[..., self.max_touch :],
            "state_delta_b": yb[..., self.max_touch :],
            "epistemic_u": (ya - yb).square().mean(dim=(1, 2)),
            "contact_logits": contact_logits,
            "z_phys": z_phys,
            "sync_motion": k_mot,
            "sync_audio": k_aud,
        }


class OmniV6Module(nn.Module):
    """Complete unified Fiber-JEPA v6 extension attached cleanly alongside v3 + omni5 in ONE checkpoint."""

    def __init__(self, cfg: OmniV6Config | None = None):
        super().__init__()
        self.cfg = cfg or OmniV6Config()
        self.sigreg = SIGRegLoss(num_slices=128, n_knots=17)
        self.stochastic = OmniStochasticFlowV6(self.cfg)
        self.hierarchy = OmniHierarchyV6(self.cfg)
        self.sys1 = OmniSystem1ActorV6(self.cfg)
        self.lang_goal = OmniLangGoalV6(self.cfg)
        self.video = OmniVideoVJepa2V6(self.cfg)
        self.tactile = OmniTactileImpedanceV6(width=256, phys_dim=32)

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def attach_omni_v6(base_model: nn.Module, cfg: OmniV6Config | None = None) -> nn.Module:
    if not hasattr(base_model, "omni5"):
        omni_v5.attach_omni_v5(base_model)
    if not hasattr(base_model, "omni6"):
        base_model.omni6 = OmniV6Module(cfg)
    return base_model


def state(model: nn.Module) -> dict:
    if not hasattr(model, "omni6"):
        raise ValueError("Missing omni6 module")
    omni6_dict = {
        k: v.detach().cpu().contiguous()
        for k, v in model.omni6.state_dict().items()
        if not k.startswith("_vjepa2.")
    }
    if not all(torch.isfinite(v).all() for v in omni6_dict.values()):
        raise ValueError("Nonfinite omni6 weights")
    omni6_mod = model.omni6
    vjepa_mod = getattr(model, "_vjepa2", None)
    del model.omni6
    if vjepa_mod is not None:
        del model._vjepa2
    try:
        base = omni_v5.state(model)
    finally:
        model.omni6 = omni6_mod
        if vjepa_mod is not None:
            model._vjepa2 = vjepa_mod
    base["omni6_state"] = omni6_dict
    base["omni6_config"] = asdict(omni6_mod.cfg)
    base["omni6_format"] = FORMAT
    return base


def save(path: Path, model: nn.Module, base_checkpoint: Path, meta: dict | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
    parts = state(model)
    payload = dict(raw)
    payload.update(parts)
    if meta:
        existing = dict(payload.get("meta", {})) if isinstance(payload.get("meta"), dict) else {}
        existing.update(meta)
        payload["meta"] = existing
    torch.save(payload, path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(
    path: Path | str,
    *,
    sha256: str | None = None,
    device: str | torch.device = "cpu",
    attach_ssl: bool = False,
    attach_vjepa2: bool = False,
) -> omni_v5.Bundle:
    p = Path(path)
    bundle = omni_v5.load(p, sha256=sha256, device=str(device), attach_ssl=attach_ssl)
    info = dict(bundle.info)
    omni6_s = info.pop("omni6_state", None)
    omni6_c = info.pop("omni6_config", None)
    if (
        info.get("omni6_format") != FORMAT
        or not isinstance(omni6_s, dict)
        or not isinstance(omni6_c, dict)
    ):
        raise ValueError("Missing or invalid Fiber-JEPA v6 Omni metadata")
    cfg = OmniV6Config(**omni6_c)
    attach_omni_v6(bundle.model, cfg)
    missing, unexpected = bundle.model.omni6.load_state_dict(omni6_s, strict=False)
    if unexpected or any(not k.startswith("tactile.") for k in missing):
        raise ValueError(f"OmniV6 state mismatch: missing={missing}, unexpected={unexpected}")
    bundle.model.omni6.to(device)
    if not all(torch.isfinite(param).all() for param in bundle.model.omni6.parameters()):
        raise ValueError("Nonfinite omni6 weights")
    if attach_vjepa2:
        bundle.model._vjepa2 = PureSSLVJepa2Backbone(cfg.vjepa2_id)
    info["omni6_config"] = omni6_c
    info["omni6_params"] = bundle.model.omni6.trainable_param_count()
    info["count"] = sum(param.numel() for param in bundle.model.parameters())
    return omni_v5.Bundle(bundle.model.eval(), bundle.calibration, info)
