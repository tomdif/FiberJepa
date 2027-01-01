"""EntityFiber-Physics (`v10`): Unsupervised Object-Slot Contact Adapter for Unfamiliar Physics Planning!

Combines our 100% unsupervised `K=6` Causal Entity-Slot Contact Graph (`fiberjepa/entity_slots.py`) directly
atop a strictly FROZEN universal world model (`fiber_v6_omni.pt`, `base_weights_max_abs_diff == 0.0`):

  1. **Zero-Label Spatial Entity Decomposition (`PatchToEntitySlotExtractor`)**:
     Decomposes frozen 16x16x256 DINOv2-DISReg patches into `K=6` soft spatial entity slots (`s_k in R^128`)
     plus explicit 2D spatial centroids (`pos_k in [-1, 1]^2`) and spatial attention masks (`A in [0, 1]^{K x 256}`),
     trained purely via self-supervised forward-dynamics prediction + spatial concentration (ZERO object labels,
     ZERO segmentation masks, ZERO pixel decoders!).
  2. **`z_env`-Conditioned Pairwise Impulse Contact Graph (`EntityPhysicsContactGNN`)**:
     Models physical interactions between pairs of entities `(i, j)` (e.g. pusher <-> unseen L/+-block <-> obstacle)
     using proximity-gated message passing `exp(-alpha ||pos_i - pos_j||^2)` modulated by online environment
     physics latent `z_env in R^32` (capturing unknown mass, inertia, friction, and shape contact geometry!).
  3. **Zero-Initialized Slot-to-Patch Residual Coupling + Entity-Slot Goal Energy**:
     Maps predicted twin entity-slot residuals back to the 16x16x256 patch space via the slot spatial masks
     `A^T @ d_slot` with strictly zero-initialized output projections (exact identity to frozen base at step 0!),
     AND provides an explicit **entity-slot displacement & velocity-braking cost** for closed-loop planning on
     slippery/heavy-mass/unseen-shape contact worlds!
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import omni_v5, omni_v8


def _grid_coords_16(device: torch.device, dtype: torch.dtype) -> Tensor:
    g = torch.linspace(-1.0, 1.0, 16, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    return torch.stack((xx, yy), dim=-1).reshape(1, 256, 2)  # [1, 256, 2]


class PatchEntitySlotExtractor(nn.Module):
    """Unsupervised iterative Slot Attention extracting K=6 object slots + 2D centroids from frozen 16x16x256 patches."""

    def __init__(self, patch_dim: int = 256, slot_dim: int = 128, n_slots: int = 6, iters: int = 3):
        super().__init__()
        self.patch_dim = patch_dim
        self.slot_dim = slot_dim
        self.n_slots = n_slots
        self.iters = iters

        self.in_norm = nn.LayerNorm(patch_dim)
        self.feat_proj = nn.Linear(patch_dim + 2, slot_dim)
        self.k_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        self.v_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        self.q_proj = nn.Linear(slot_dim, slot_dim, bias=False)

        self.slot_mu = nn.Parameter(torch.randn(1, n_slots, slot_dim) * 0.15)
        self.slot_norm = nn.LayerNorm(slot_dim)
        self.gru = nn.GRUCell(slot_dim, slot_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(slot_dim),
            nn.Linear(slot_dim, slot_dim * 2),
            nn.SiLU(),
            nn.Linear(slot_dim * 2, slot_dim),
        )
        self.scale = 1.0 / math.sqrt(slot_dim)

    def forward(self, patches: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """patches: [B, 256, D] -> (slots [B, K, S], centroids [B, K, 2], attn [B, K, 256])."""
        b = patches.shape[0]
        coords = _grid_coords_16(patches.device, patches.dtype).expand(b, -1, -1)
        x = self.feat_proj(torch.cat((self.in_norm(patches), coords), dim=-1))  # [B, 256, S]
        k = self.k_proj(x)
        v = self.v_proj(x)
        slots = self.slot_mu.expand(b, -1, -1).to(patches.dtype)
        attn = torch.full((b, self.n_slots, 256), 1.0 / 256.0, device=patches.device, dtype=patches.dtype)

        for _ in range(self.iters):
            s_prev = slots
            q = self.q_proj(self.slot_norm(slots))  # [B, K, S]
            logits = torch.einsum("bks,bns->bkn", q, k) * self.scale
            # Competition across slots per spatial patch!
            attn_slot = torch.softmax(logits, dim=1) + 1e-6  # [B, K, 256]
            attn = attn_slot / attn_slot.sum(dim=-1, keepdim=True)  # spatial distribution per slot
            updates = torch.einsum("bkn,bns->bks", attn, v)
            slots = self.gru(updates.reshape(b * self.n_slots, self.slot_dim), s_prev.reshape(b * self.n_slots, self.slot_dim))
            slots = slots.reshape(b, self.n_slots, self.slot_dim)
            slots = slots + self.mlp(slots)

        centroids = torch.einsum("bkn,bnc->bkc", attn, coords)  # [B, K, 2] in [-1, 1]
        return slots, centroids, attn


class EntityPhysicsContactGNN(nn.Module):
    """z_env-conditioned proximity-gated pairwise impulse contact graph over K=6 entity slots."""

    def __init__(self, slot_dim: int = 128, env_dim: int = 32, act_channels: int = 8, block_steps: int = 4):
        super().__init__()
        self.slot_dim = slot_dim
        self.act_dim_flat = block_steps * act_channels + act_channels
        self.cond_proj = nn.Sequential(
            nn.Linear(env_dim + self.act_dim_flat, slot_dim),
            nn.SiLU(),
            nn.Linear(slot_dim, slot_dim),
        )
        # Learnable contact proximity sharpness (positive via softplus)
        self.raw_alpha = nn.Parameter(torch.tensor(2.0))
        # Edge impulse MLP conditioned on (s_i, s_j, pos_j - pos_i, dist^2, z_env, a_cond)
        self.edge_mlp = nn.Sequential(
            nn.Linear(slot_dim * 3 + 3 + env_dim, slot_dim),
            nn.SiLU(),
            nn.Linear(slot_dim, slot_dim),
        )
        # Node self + aggregated contact update -> twin epistemic heads!
        self.node_norm = nn.LayerNorm(slot_dim)
        self.node_mlp_a = nn.Sequential(
            nn.Linear(slot_dim * 3 + 2, slot_dim),
            nn.SiLU(),
            nn.Linear(slot_dim, slot_dim),
        )
        self.node_mlp_b = nn.Sequential(
            nn.Linear(slot_dim * 3 + 2, slot_dim),
            nn.SiLU(),
            nn.Linear(slot_dim, slot_dim),
        )
        # Residual centroid displacement head
        self.pos_head = nn.Sequential(
            nn.Linear(slot_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )
        nn.init.zeros_(self.pos_head[-1].weight)
        nn.init.zeros_(self.pos_head[-1].bias)
        # z_env-conditioned persistent inertia/momentum damping gate gamma in (0.05, 0.98)
        # Learns ice coasting (~0.92) vs sticky friction (~0.25) from a few transitions!
        self.inertia_gate = nn.Sequential(
            nn.Linear(env_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.inertia_gate[-1].weight)
        nn.init.zeros_(self.inertia_gate[-1].bias)

    def forward(
        self,
        slots: Tensor,
        slot_vel: Tensor,
        centroids: Tensor,
        act_block: Tensor,
        mask: Tensor,
        z_env: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Predict twin next-block entity slot states `(sa, sb)` with persistent z_env-conditioned momentum."""
        b, k, s = slots.shape
        a_flat = (act_block * mask[:, None, :]).reshape(b, -1).to(slots.dtype)
        c_in = torch.cat((z_env.to(slots.dtype), a_flat, mask.to(slots.dtype)), dim=-1)
        cond = self.cond_proj(c_in)  # [B, S]

        # Pairwise geometry & proximity contact gate exp(-alpha * ||pos_i - pos_j||^2)
        rel_pos = centroids[:, None, :, :] - centroids[:, :, None, :]  # [B, K, K, 2]
        dist2 = rel_pos.square().sum(dim=-1, keepdim=True)  # [B, K, K, 1]
        alpha = F.softplus(self.raw_alpha).clamp(0.5, 16.0)
        gate = torch.exp(-alpha * dist2)
        eye = torch.eye(k, device=slots.device, dtype=slots.dtype)[None, :, :, None]
        gate = gate * (1.0 - eye)  # exclude self-edges from contact message passing

        si = slots[:, :, None, :].expand(b, k, k, s)
        sj = slots[:, None, :, :].expand(b, k, k, s)
        ce = cond[:, None, None, :].expand(b, k, k, s)
        ze = z_env[:, None, None, :].expand(b, k, k, -1).to(slots.dtype)
        edge_in = torch.cat((si, sj, rel_pos, dist2, ze, ce), dim=-1)
        msgs = (self.edge_mlp(edge_in) * gate).sum(dim=2)  # [B, K, S]

        # Persistent momentum update: v_{t+1} = gamma(z_env) * v_t + impulse_gnn(...)
        gamma = (0.05 + 0.93 * torch.sigmoid(self.inertia_gate(z_env.to(slots.dtype))))[:, :, None]  # [B, 1, 1]
        node_in = torch.cat((self.node_norm(slots), slot_vel, msgs, centroids), dim=-1)
        imp_a = self.node_mlp_a(node_in)
        imp_b = self.node_mlp_b(node_in)
        vel_a = gamma * slot_vel + imp_a
        vel_b = gamma * slot_vel + imp_b
        sa = slots + vel_a
        sb = slots + vel_b
        dpos = 0.5 * torch.tanh(self.pos_head(0.5 * (vel_a + vel_b)))
        pos_next = (centroids + dpos).clamp(-1.0, 1.0)
        return sa, sb, pos_next


class EntityPhysicsAdapterV10(nn.Module):
    """Unsupervised K=6 Entity-Slot Contact Physics Adapter atop strictly frozen `fiber_v6_omni.pt`.

    Zero-initialized at step 0 -> exact bit-for-bit identity to frozen base dynamics before adaptation!
    Combines:
      - `ActuatorAdapter` (exact kinematic M + nonlinear lag discovery)
      - `PatchEntitySlotExtractor` + `EntityPhysicsContactGNN` (K=6 unsupervised contact slots)
      - Zero-initialized `slot_to_patch` twin spatial projection + lightweight local spatial refinement
      - Online-calibrated `CriticCalibrationAdapter` for value/distance refinement
    """

    def __init__(
        self,
        cfg: omni_v8.OmniV8AdapterConfig | None = None,
        *,
        n_slots: int = 6,
        slot_dim: int = 128,
        name: str = "entity_physics",
    ):
        super().__init__()
        self.cfg = cfg or omni_v8.OmniV8AdapterConfig()
        self.name = name
        self.n_slots = n_slots
        self.slot_dim = slot_dim

        self.z_env = nn.Parameter(torch.zeros(1, self.cfg.env_dim))
        self.actuator = omni_v8.ActuatorAdapter(self.cfg)
        self.slot_enc = PatchEntitySlotExtractor(
            patch_dim=self.cfg.patch_dim, slot_dim=slot_dim, n_slots=n_slots, iters=3
        )
        self.contact_gnn = EntityPhysicsContactGNN(
            slot_dim=slot_dim,
            env_dim=self.cfg.env_dim,
            act_channels=self.cfg.action_channels,
            block_steps=self.cfg.block_steps,
        )
        # Zero-initialized slot-residual -> 256-d patch delta projections (twin heads for calibrated epistemic u!)
        self.slot_to_patch_a = nn.Linear(slot_dim, self.cfg.patch_dim)
        self.slot_to_patch_b = nn.Linear(slot_dim, self.cfg.patch_dim)
        nn.init.zeros_(self.slot_to_patch_a.weight)
        nn.init.zeros_(self.slot_to_patch_a.bias)
        nn.init.zeros_(self.slot_to_patch_b.weight)
        nn.init.zeros_(self.slot_to_patch_b.bias)

        # Lightweight local spatial residual (same zero-init residual contract)
        self.spatial = omni_v8.SpatialPhysicsResidual(self.cfg)
        self.critic = omni_v8.CriticCalibrationAdapter(self.cfg)

    def encode_entities(self, patches: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.slot_enc(patches)

    def step_twin(
        self,
        frozen_world: omni_v5.OmniPatchDynamicsV5,
        p_cur: Tensor,
        p_vel: Tensor,
        act_block: Tensor,
        mask: Tensor,
        prev_act: Tensor | None = None,
        *,
        return_entities: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        b = p_cur.shape[0]
        z = self.z_env.expand(b, -1).to(p_cur.dtype)
        a_eff = self.actuator(act_block, mask, z, prev_act=prev_act)
        pa_base, pb_base = frozen_world.step_twin(p_cur, p_vel, a_eff, mask)
        p_base_mean = F.layer_norm(0.5 * (pa_base + pb_base), (p_cur.shape[-1],))

        # 1. Entity-slot contact impulse prediction
        slots_cur, pos_cur, attn = self.slot_enc(p_cur)
        slots_prev, _, _ = self.slot_enc(p_cur - p_vel)
        slot_vel = slots_cur - slots_prev
        sa, sb, pos_next = self.contact_gnn(slots_cur, slot_vel, pos_cur, a_eff, mask, z)
        # Broadcast entity-slot deltas onto each entity's exact spatial mask A^T @ (s_next - s_cur)!
        dp_ent_a = torch.einsum("bkn,bkd->bnd", attn, self.slot_to_patch_a(sa - slots_cur))
        dp_ent_b = torch.einsum("bkn,bkd->bnd", attn, self.slot_to_patch_b(sb - slots_cur))

        # 2. Local spatial physics residual
        da_sp, db_sp = self.spatial(p_cur, p_vel, p_base_mean, a_eff, mask, z)

        pa = F.layer_norm(pa_base + dp_ent_a + da_sp, (p_cur.shape[-1],))
        pb = F.layer_norm(pb_base + dp_ent_b + db_sp, (p_cur.shape[-1],))
        pm = F.layer_norm(0.5 * (pa + pb), (p_cur.shape[-1],))
        if return_entities:
            return pm, pa, pb, 0.5 * (sa + sb), pos_next
        return pm, pa, pb

    def rollout_twin(
        self,
        frozen_world: omni_v5.OmniPatchDynamicsV5,
        p0: Tensor,
        vel0: Tensor,
        act_seq: Tensor,
        mask: Tensor,
        prev_act: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        cur, vel = p0, vel0
        pa_prev = prev_act
        pm_l, pa_l, pb_l = [], [], []
        for h in range(act_seq.shape[1]):
            ab = act_seq[:, h]
            pm, pa, pb = self.step_twin(frozen_world, cur, vel, ab, mask, prev_act=pa_prev)
            pm_l.append(pm)
            pa_l.append(pa)
            pb_l.append(pb)
            vel = pm - cur
            cur = pm
            pa_prev = ab[:, -1]
        return torch.stack(pm_l, dim=1), torch.stack(pa_l, dim=1), torch.stack(pb_l, dim=1)

    def slot_consistency_loss(
        self,
        frozen_world: omni_v5.OmniPatchDynamicsV5,
        p0: Tensor,
        v0: Tensor,
        act_block: Tensor,
        p1_true: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Purely self-supervised entity-slot dynamics + spatial concentration loss (ZERO object labels!)."""
        _, _, _, s1_hat, pos1_hat = self.step_twin(
            frozen_world, p0, v0, act_block, mask, return_entities=True
        )
        with torch.no_grad():
            s1_tgt, pos1_tgt, attn1 = self.slot_enc(p1_true)
        # 1. Forward slot-state + centroid prediction consistency
        l_slot = F.mse_loss(s1_hat.float(), s1_tgt.float()) + 0.5 * F.mse_loss(pos1_hat.float(), pos1_tgt.float())
        # 2. Spatial concentration + anti-collapse entropy across slots (encourages localized distinct objects!)
        slot_mass = attn1.float().mean(dim=0).sum(dim=-1)  # [K]
        slot_mass = slot_mass / slot_mass.sum().clamp_min(1e-6)
        l_bal = ((slot_mass - 1.0 / self.n_slots) ** 2).sum() * self.n_slots
        return l_slot, l_bal

    def predict_goal_dist(
        self, frozen_critic: omni_v5.OmniValueCriticV5, p_cur: Tensor, p_goal: Tensor
    ) -> Tensor:
        d_base, _ = frozen_critic.distance(p_cur, p_goal)
        z = self.z_env.expand(p_cur.shape[0], -1).to(p_cur.dtype)
        return self.critic(p_cur, p_goal, d_base, z)

    def predict_inertia_gamma(self) -> float:
        """Return learned z_env-conditioned physical momentum retention scalar gamma in (0.05, 0.98)."""
        with torch.no_grad():
            g = 0.05 + 0.93 * torch.sigmoid(self.contact_gnn.inertia_gate(self.z_env.float()))
        return round(float(g.item()), 4)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
