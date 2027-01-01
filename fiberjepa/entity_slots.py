"""EntityFiber-JEPA: Unsupervised Causal Entity-Slot Contact Graph for Multi-Body Rigid-Body World Modeling.

Discovers K unsupervised spatial entity slots directly from Pure-JEPA patch grids (ZERO object labels, ZERO
segmentation masks, ZERO pixel decoder!) and computes explicit proximity-gated pairwise contact impulse messages
between interacting entities (e.g., effector <-> pushable block <-> obstacles), fused back into the patch fiber.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _make_2d_coords(grid_h: int, grid_w: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    ys = torch.linspace(-1.0, 1.0, grid_h, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, grid_w, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((gx, gy), dim=-1).reshape(grid_h * grid_w, 2)  # [N, 2]


class CausalEntitySlotEncoder(nn.Module):
    """Lightweight 2-step Slot Attention extracting K spatial entities (appearance + differentiable 2D centroid)."""

    def __init__(self, dim: int = 192, n_slots: int = 6, grid_h: int = 12, grid_w: int = 12, iters: int = 2):
        super().__init__()
        self.dim = dim
        self.n_slots = n_slots
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.iters = iters

        self.pos_proj = nn.Linear(2, dim)
        self.slot_init = nn.Parameter(torch.randn(1, n_slots, dim) * 0.08)
        self.norm_in = nn.LayerNorm(dim)
        self.norm_slot = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.gru = nn.GRUCell(dim, dim)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))
        self.register_buffer("coords", _make_2d_coords(grid_h, grid_w, torch.device("cpu"), torch.float32), persistent=False)

    def forward(self, patches: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """patches: [B, N, D] -> (slots [B, K, D], centroids [B, K, 2], attn_slot_over_patch [B, K, N])."""
        b, n, d = patches.shape
        coords = self.coords.to(device=patches.device, dtype=patches.dtype)
        x = self.norm_in(patches + self.pos_proj(coords)[None])
        k_proj = self.to_k(x)  # [B, N, D]
        v_proj = self.to_v(x)
        slots = self.slot_init.to(dtype=patches.dtype).expand(b, -1, -1)
        scale = 1.0 / math.sqrt(d)

        attn_norm = None
        for _ in range(self.iters):
            s_prev = slots
            q = self.to_q(self.norm_slot(slots))  # [B, K, D]
            logits = torch.einsum("bkd,bnd->bkn", q, k_proj) * scale
            # Competition across slots at each spatial patch -> clean disjoint entity ownership!
            attn = torch.softmax(logits.float(), dim=1).to(patches.dtype)  # [B, K, N]
            attn_sum = attn.sum(dim=-1, keepdim=True).clamp_min(1e-5)
            attn_norm = attn / attn_sum  # [B, K, N] sums to 1 over patches for each slot!
            updates = torch.einsum("bkn,bnd->bkd", attn_norm, v_proj)
            slots = self.gru(updates.reshape(b * self.n_slots, d), s_prev.reshape(b * self.n_slots, d)).reshape(
                b, self.n_slots, d
            )
            slots = slots + self.mlp(slots)

        assert attn_norm is not None
        centroids = torch.einsum("bkn,nc->bkc", attn_norm, coords)  # [B, K, 2]
        return F.layer_norm(slots, (d,)), centroids, attn_norm


class ContactImpulseInteractionLayer(nn.Module):
    """Explicit proximity-gated pairwise rigid-body contact impulse message passing over K entity slots!

    Optionally conditioned on stochastic latent `z_in` (`z_dim > 0`) so environment stochasticity (e.g., Grid9 L4)
    flows cleanly into `z` without corrupting deterministic rigid-body contact impulses!
    """

    def __init__(self, dim: int = 192, act_dim: int = 2, ctx_dim: int = 192, n_slots: int = 6, z_dim: int = 0):
        super().__init__()
        self.dim = dim
        self.n_slots = n_slots
        self.z_dim = z_dim
        self.log_contact_sharpness = nn.Parameter(torch.tensor(2.2))  # exp(-alpha * d^2) spatial contact kernel

        # Pairwise edge contact gate g_ij and impulse message m_ij
        edge_in = dim * 2 + 3 + act_dim  # (s_i, s_j, dr_x, dr_y, d^2, act)
        self.contact_gate = nn.Sequential(
            nn.Linear(edge_in, dim // 2),
            nn.SiLU(),
            nn.Linear(dim // 2, 1),
        )
        self.impulse_msg = nn.Sequential(
            nn.Linear(edge_in + dim, dim),  # + (v_j - v_i) relative latent velocity
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.node_update = nn.Sequential(
            nn.LayerNorm(dim * 3 + act_dim + ctx_dim + z_dim),
            nn.Linear(dim * 3 + act_dim + ctx_dim + z_dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim * 2),  # twin-head slot deltas (ds_a, ds_b)
        )
        # Zero-init readout so early training preserves smooth base patch dynamics and activates contact cleanly!
        nn.init.zeros_(self.node_update[-1].weight)
        nn.init.zeros_(self.node_update[-1].bias)

        # Broadcast updated slots back into spatial patch grid (conditioned on spatial ownership + proximity!)
        self.broadcast_proj = nn.Linear(dim, dim, bias=False)
        self.out_scale = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        slots: Tensor,
        slot_vel: Tensor,
        centroids: Tensor,
        attn_slot_patch: Tensor,
        act: Tensor,
        h_ctx: Tensor,
        z: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute pairwise contact impulses -> twin spatial patch residuals `(dp_a, dp_b, contact_matrix [B,K,K])`."""
        b, k, d = slots.shape
        si = slots[:, :, None, :].expand(b, k, k, d)
        sj = slots[:, None, :, :].expand(b, k, k, d)
        rel_v = slot_vel[:, None, :, :] - slot_vel[:, :, None, :]  # [B, K, K, D]
        dr = centroids[:, None, :, :] - centroids[:, :, None, :]  # [B, K, K, 2]
        d2 = dr.square().sum(dim=-1, keepdim=True)  # [B, K, K, 1]
        a_e = act[:, None, None, :].expand(b, k, k, -1).to(slots.dtype)

        edge_feat = torch.cat((si, sj, dr, d2, a_e), dim=-1)
        alpha = F.softplus(self.log_contact_sharpness).clamp(0.5, 16.0)
        prox = torch.exp(-alpha * d2.float()).to(slots.dtype)
        # Exclude self-edges (i == j)
        no_self = (1.0 - torch.eye(k, device=slots.device, dtype=slots.dtype))[None, :, :, None]
        g_ij = torch.sigmoid(self.contact_gate(edge_feat)) * prox * no_self  # [B, K, K, 1]

        msg = g_ij * self.impulse_msg(torch.cat((edge_feat, rel_v), dim=-1))  # [B, K, K, D]
        agg_msg = msg.sum(dim=2)  # [B, K, D]

        parts = [
            slots,
            slot_vel,
            agg_msg,
            act[:, None, :].expand(b, k, -1).to(slots.dtype),
            h_ctx[:, None, :].expand(b, k, -1).to(slots.dtype),
        ]
        if self.z_dim > 0:
            z_t = slots.new_zeros((b, self.z_dim)) if z is None else z.to(slots.dtype)
            parts.append(z_t[:, None, :].expand(b, k, -1))
        node_in = torch.cat(parts, dim=-1)
        ds_a, ds_b = self.node_update(node_in).chunk(2, dim=-1)  # [B, K, D] each

        # Spatial broadcast back to patches via soft ownership transpose (attn [B, K, N] -> [B, N, K])
        w_bcast = attn_slot_patch.transpose(1, 2)  # [B, N, K]
        w_bcast = w_bcast / w_bcast.sum(dim=-1, keepdim=True).clamp_min(1e-4)
        sc = self.out_scale.to(slots.dtype)
        dp_a = sc * torch.einsum("bnk,bkd->bnd", w_bcast, self.broadcast_proj(ds_a))
        dp_b = sc * torch.einsum("bnk,bkd->bnd", w_bcast, self.broadcast_proj(ds_b))
        return dp_a, dp_b, g_ij.squeeze(-1)


def slot_separation_loss(centroids: Tensor, min_dist: float = 0.25) -> Tensor:
    """Unsupervised spatial centroid diversity: keeps discovered entity slots distinct without ANY object labels!"""
    b, k, _ = centroids.shape
    diff = centroids[:, :, None, :] - centroids[:, None, :, :]
    dist = diff.square().sum(dim=-1).add(1e-6).sqrt()  # [B, K, K]
    eye = torch.eye(k, device=centroids.device, dtype=torch.bool)[None]
    repel = F.relu(min_dist - dist).masked_fill(eye, 0.0)
    return repel.sum(dim=(1, 2)).mean() / max(1, k * (k - 1))
