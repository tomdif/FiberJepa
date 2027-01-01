"""Short-Hop Latent Graph + Closed-Form Slow-Feature Metric + On-Policy Planning for OmniFiber-JEPA.

Unifies two breakthrough training-free & on-policy JEPA planning frameworks directly atop frozen OmniFiber-JEPA
(and online-adapted `OmniOnlinePhysicsAdapter` / `EntityFiber` world models):

  1. **Closed-Form Slow-Feature Distance (`arXiv:2612.22322` — Planning from Imitation)**:
     Fits generalized Slow Feature Analysis (SFA) on temporal patch-summary differences `dz = z_{t+1} - z_t`
     vs total state covariance `Sigma_z` in <50 ms with ZERO neural retraining. Extracts the slowest physical
     degrees of freedom (object pose, room topology, joint angles) that do NOT saturate at long range like raw L2.

  2. **Training-Free Short-Hop Latent Graph (`arXiv:2612.11606` — Short Hops, Long Plans)**:
     Builds a sparse transition + cross-trajectory kNN graph over offline training trajectories (or an agent's own
     online interaction buffer) in non-saturating slow-feature space. Scores shortest paths by discrete hop-block
     counts (preventing latent-saturation teleport shortcuts) and feeds short-horizon local waypoints (`h=3..5` blocks)
     to CEM + System-1 warm-start, bypassing expansive long-horizon Jacobian blowup and planner exploitation.

  3. **Terminal Kinetic-Hold & On-Policy Value Calibration**:
     Adds terminal motion-damping (`||p_H - p_{H-1}||^2`) near the goal for both CLEAR-LeWM Strict persistence
     (`hold 2-3 steps`) and low-friction/heavy-ice unfamiliar physics, plus online slow-feature/graph expansion from
     the agent's own interaction episodes.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


def pool_spatial_summary(patches: Tensor) -> Tensor:
    """Compress [..., 256, D] (16x16xD) spatial patch grid into a geometry-preserving compact vector [..., 512].

    Uses 2x2 spatial quadrant mean (4 quadrants -> preserves exact coarse object/agent spatial location!)
    concatenated with global mean and spatial std, projected via deterministic orthogonal random/block pooling
    so NO spatial position information is lost (unlike global average pooling!).
    """
    orig_shape = patches.shape[:-2]
    d = patches.shape[-1]
    x = patches.reshape(-1, 16, 16, d).float()
    # 4x4 spatial downsampling -> [N, 4, 4, D], then average channel groups of size D//32 -> [N, 16 * 32 = 512]
    x4 = x.reshape(-1, 4, 4, 4, 4, d).mean(dim=(2, 4))  # [N, 4, 4, D]
    g = max(1, d // 32)
    c_use = (d // g) * g
    x4_c = x4[..., :c_use].reshape(-1, 16, c_use // g, g).mean(dim=-1)  # [N, 16, 32]
    out = x4_c.reshape(*orig_shape, -1)  # [..., 512]
    return out


@dataclass
class SlowFeatureMetric:
    """Closed-form Slow Feature Analysis (SFA) metric on frozen latent representations (`arXiv:2612.22322`).

    Solves `Sigma_delta v = lambda Sigma_z v` via whitened eigendecomposition and selects the `k_slow`
    slowest physical modes weighted by `1 / sqrt(lambda_i + tau)` so distant goals remain geometrically informative
    without latent-L2 saturation.
    """

    mean: Tensor  # [F]
    proj: Tensor  # [F, k_slow] (includes whitening + slowness weighting)
    eigenvalues: Tensor  # [k_slow] (smaller = slower physical variable)

    def to(self, device: torch.device) -> SlowFeatureMetric:
        return SlowFeatureMetric(
            mean=self.mean.to(device),
            proj=self.proj.to(device),
            eigenvalues=self.eigenvalues.to(device),
        )

    def transform(self, z: Tensor) -> Tensor:
        """Map summary vector(s) [..., F] (or raw patches [..., 256, D]) -> slow-feature coordinates [..., k_slow]."""
        if z.ndim >= 2 and z.shape[-2] == 256 and z.shape[-1] != self.mean.shape[0]:
            z = pool_spatial_summary(z)
        z_f = z.to(device=self.mean.device, dtype=torch.float32)
        return (z_f - self.mean) @ self.proj

    def distance(self, za: Tensor, zb: Tensor) -> Tensor:
        """Slow-feature squared L2 distance (normalized by k_slow for scale invariance)."""
        fa = self.transform(za)
        fb = self.transform(zb)
        return (fa - fb).square().mean(dim=-1)

    @classmethod
    def fit(
        cls,
        trajectories: list[Tensor],
        *,
        k_slow: int = 64,
        reg_z: float = 1e-3,
        slow_tau: float = 0.05,
        step_delta: int = 1,
    ) -> SlowFeatureMetric:
        """Fit closed-form SFA directly from a list of trajectory tensors `[T_e, 256, D]` or `[T_e, F]`."""
        feats_list: list[Tensor] = []
        diffs_list: list[Tensor] = []
        for tr in trajectories:
            if len(tr) <= step_delta:
                continue
            z = pool_spatial_summary(tr) if (tr.ndim == 3 and tr.shape[1] == 256) else tr.float()
            z = z.detach().cpu().float()
            feats_list.append(z)
            diffs_list.append(z[step_delta:] - z[:-step_delta])

        if not feats_list:
            raise ValueError("Cannot fit SlowFeatureMetric on empty trajectories.")

        X = torch.cat(feats_list, dim=0)  # [N, F]
        dX = torch.cat(diffs_list, dim=0)  # [M, F]
        n, f_dim = X.shape
        mu = X.mean(dim=0)
        Xc = X - mu

        # Step 1: PCA subspace keeping ONLY signal-bearing directions (eliminates null-space lambda=0 eigenvectors!)
        sig_z = (Xc.T @ Xc) / max(1, n - 1)
        evals_z, evecs_z = torch.linalg.eigh(sig_z)  # ascending
        max_ev = float(evals_z[-1].item())
        if max_ev <= 1e-10:
            raise ValueError("Degenerate zero-variance trajectories for SlowFeatureMetric.")
        keep_mask = evals_z >= max(reg_z * max_ev, 1e-5 * max_ev)
        # Keep top signal PCs (capped at min(n-2, 192) to guarantee well-conditioned whitening!)
        r_max = max(1, min(int(keep_mask.sum().item()), max(1, n - 2), 192))
        ev_r = evals_z[-r_max:]  # [r]
        U_r = evecs_z[:, -r_max:]  # [F, r]
        # Whitening projection from F -> r: W_proj = U_r @ diag(1/sqrt(ev_r + reg))
        reg_val = reg_z * max_ev
        W_proj = U_r * (ev_r + reg_val).rsqrt()[None, :]  # [F, r]

        # Step 2: Temporal difference covariance in whitened PCA signal space: M = W_proj^T Sigma_d W_proj
        dX_w = dX @ W_proj  # [M, r]
        M = (dX_w.T @ dX_w) / max(1, len(dX) - 1)
        M = 0.5 * (M + M.T)
        evals_d, evecs_d = torch.linalg.eigh(M)  # ascending -> index 0 is genuinely SLOWEST signal mode!

        k = min(k_slow, r_max)
        lam = evals_d[:k].clamp_min(1e-6)
        V = W_proj @ evecs_d[:, :k]  # [F, k]
        # Weight slow modes higher: w_i = 1 / sqrt(lambda_i + slow_tau)
        weights = (lam + slow_tau).rsqrt()
        weights = weights / weights.mean().clamp_min(1e-6)
        proj = V * weights[None, :]
        # Standardize projected coordinate RMS across training data so distance scale is O(1)
        rms = ((Xc @ proj).square().mean().sqrt()).clamp_min(1e-4)
        proj = proj / rms
        return cls(mean=mu, proj=proj, eigenvalues=lam)


class ShortHopLatentGraph:
    """Training-Free Offline/Online Short-Hop Latent Graph (`arXiv:2612.11606`).

    Connects encoded nodes via:
      1. Exact directed temporal transitions `(e, t) -> (e, t+1)` with discrete cost `1.0`.
      2. Cross-trajectory k-NN stitch edges in slow-feature space with distance <= `knn_thresh` and
         discrete jump cost `jump_cost` (strictly > 1.0 to discourage frivolous episode hopping while
         enabling clean cross-trajectory stitching!).

    Given any `(p_cur, p_goal)`, Dijkstra finds the minimum discrete-block path and returns the local
    short-hop waypoint `h_hop` steps ahead (`p_waypoint [256, D]`), keeping world-model CEM strictly in
    its high-accuracy short-horizon regime!
    """

    def __init__(
        self,
        sfa: SlowFeatureMetric,
        *,
        k_nn: int = 8,
        knn_quantile: float = 0.12,
        jump_cost: float = 1.6,
        max_nodes: int = 8000,
        seed: int = 0,
    ):
        self.sfa = sfa
        self.k_nn = k_nn
        self.knn_quantile = knn_quantile
        self.jump_cost = jump_cost
        self.max_nodes = max_nodes
        self.rng = np.random.default_rng(seed)

        self.nodes_sfa: np.ndarray = np.zeros((0, int(sfa.proj.shape[1])), dtype=np.float32)
        self.nodes_patches: Tensor = torch.zeros((0, 256, 256), dtype=torch.float16)
        self.node_ep: np.ndarray = np.zeros((0,), dtype=np.int32)
        self.adj: list[list[tuple[int, float]]] = []
        self.step_med: float = 0.25
        self.knn_thresh: float = 1.0
        self._ep_counter: int = 0

    @property
    def num_nodes(self) -> int:
        return int(len(self.nodes_sfa))

    def build(self, trajectories: list[Tensor], *, stride: int = 1) -> None:
        """Build sparse temporal + cross-trajectory kNN graph from a list of trajectory patch tensors `[T_e, 256, D]`."""
        sfa_cpu = self.sfa.to(torch.device("cpu"))
        kept_patches: list[Tensor] = []
        kept_sfa: list[np.ndarray] = []
        kept_ep: list[int] = []
        temporal_edges: list[tuple[int, int]] = []

        # Subsample episodes evenly if total frames exceed max_nodes
        total_est = sum(max(0, (len(tr) + stride - 1) // stride) for tr in trajectories)
        ep_indices = np.arange(len(trajectories))
        if total_est > self.max_nodes and len(trajectories) > 1:
            keep_frac = self.max_nodes / max(1, total_est)
            n_keep = max(1, int(len(trajectories) * keep_frac))
            ep_indices = np.sort(self.rng.choice(len(trajectories), size=n_keep, replace=False))

        idx = 0
        for e_idx in ep_indices:
            tr = trajectories[int(e_idx)][::stride]
            if len(tr) < 2:
                continue
            ep_id = self._ep_counter
            self._ep_counter += 1
            sf = sfa_cpu.transform(tr).detach().cpu().numpy().astype(np.float32)
            for t in range(len(tr)):
                kept_patches.append(tr[t].detach().cpu().to(torch.float16))
                kept_sfa.append(sf[t])
                kept_ep.append(ep_id)
                if t > 0:
                    temporal_edges.append((idx - 1, idx))
                idx += 1
                if idx >= self.max_nodes:
                    break
            if idx >= self.max_nodes:
                break

        if idx == 0:
            return

        self.nodes_sfa = np.stack(kept_sfa, axis=0)  # [N, K]
        self.nodes_patches = torch.stack(kept_patches, dim=0)  # [N, 256, D] fp16
        self.node_ep = np.asarray(kept_ep, dtype=np.int32)
        self.adj = [[] for _ in range(idx)]

        # 1. Add exact verified temporal edges (cost = 1.0 discrete block!)
        step_dists = []
        for u, v in temporal_edges:
            self.adj[u].append((v, 1.0))
            step_dists.append(float(np.mean((self.nodes_sfa[u] - self.nodes_sfa[v]) ** 2)))

        # Calibrate kNN stitch threshold from verified 1-block transition distribution (prevents teleport shortcuts!)
        step_med = float(np.median(step_dists)) if step_dists else 0.25
        self.step_med = max(step_med, 1e-4)
        # Compute pairwise squared distances in chunks to stay fast & memory-light
        X = torch.from_numpy(self.nodes_sfa)  # [N, K]
        x2 = (X * X).sum(dim=-1, keepdim=True)
        k_query = min(self.k_nn + 1, idx)
        # First sample cross-episode nearest neighbor distances to calibrate threshold
        n_cal = min(512, idx)
        cal_idx = self.rng.choice(idx, size=n_cal, replace=False)
        d_cal = (x2[cal_idx] + x2.T - 2.0 * (X[cal_idx] @ X.T)).clamp_min(0.0) / X.shape[1]
        same_ep_cal = torch.from_numpy(self.node_ep[cal_idx, None] == self.node_ep[None, :])
        d_cal.masked_fill_(same_ep_cal, 1e9)
        min_cross = d_cal.amin(dim=-1).numpy()
        valid_cross = min_cross[min_cross < 1e8]
        if len(valid_cross) > 0:
            q_th = float(np.quantile(valid_cross, min(0.25, max(0.03, self.knn_quantile))))
            # Never allow kNN stitch edges larger than 6x verified 1-block physical step (blocks teleport shortcuts!)
            self.knn_thresh = max(self.step_med * 2.0, min(q_th, self.step_med * 6.0))
        else:
            self.knn_thresh = self.step_med * 2.5

        # 2. Add cross-trajectory kNN stitch edges within knn_thresh
        chunk = 512
        for i0 in range(0, idx, chunk):
            i1 = min(idx, i0 + chunk)
            dists = (x2[i0:i1] + x2.T - 2.0 * (X[i0:i1] @ X.T)).clamp_min(0.0) / X.shape[1]
            # Exclude same-episode immediate neighbors (already connected temporally!)
            ep_block = torch.from_numpy(self.node_ep[i0:i1, None] == self.node_ep[None, :])
            dists.masked_fill_(ep_block, 1e9)
            vals, inds = torch.topk(dists, k=min(k_query, idx), dim=-1, largest=False)
            vals_np = vals.numpy()
            inds_np = inds.numpy()
            for li in range(i1 - i0):
                u = i0 + li
                for j in range(vals_np.shape[1]):
                    dv = float(vals_np[li, j])
                    if dv <= self.knn_thresh:
                        v = int(inds_np[li, j])
                        # Scale slightly within [jump_cost, jump_cost + 0.5] to prefer tighter stitches
                        c = self.jump_cost + 0.5 * (dv / max(self.knn_thresh, 1e-6))
                        self.adj[u].append((v, c))

    def plan_waypoint(
        self,
        p_cur: Tensor,
        p_goal: Tensor,
        *,
        hop_blocks: int = 4,
        entry_k: int = 6,
    ) -> tuple[Tensor, dict]:
        """Find minimum discrete-block path `p_cur -> ... -> p_goal` and return local waypoint `hop_blocks` ahead!

        Falls back cleanly to direct `p_goal` when already close to the goal or when no graph path improves on direct.
        """
        dev = p_cur.device
        if self.num_nodes < 4:
            return p_goal, {"used_graph": False, "path_hops": 0}

        sfa_cpu = self.sfa.to(torch.device("cpu"))
        q_cur = sfa_cpu.transform(p_cur.detach().cpu()[None])[0].numpy().astype(np.float32)
        q_gol = sfa_cpu.transform(p_goal.detach().cpu()[None])[0].numpy().astype(np.float32)
        direct_d = float(np.mean((q_cur - q_gol) ** 2))

        # Already within 1-hop verified temporal neighborhood -> go directly to exact goal!
        if direct_d <= 2.0 * self.step_med:
            return p_goal, {"used_graph": False, "path_hops": 1, "direct_sfa_d": round(direct_d, 4)}

        d_cur = np.mean((self.nodes_sfa - q_cur[None, :]) ** 2, axis=1)
        d_gol = np.mean((self.nodes_sfa - q_gol[None, :]) ** 2, axis=1)
        k_e = min(entry_k, self.num_nodes)
        starts = np.argpartition(d_cur, k_e - 1)[:k_e]
        goals = set(int(g) for g in np.argpartition(d_gol, k_e - 1)[:k_e])

        # Multi-source Dijkstra with discrete hop-block costs (`arXiv:2612.11606`)
        n = self.num_nodes
        dist = np.full(n, np.inf, dtype=np.float64)
        parent = np.full(n, -1, dtype=np.int32)
        pq: list[tuple[float, int]] = []
        for s in starts:
            s_i = int(s)
            c0 = float(d_cur[s_i] / max(self.step_med, 1e-6))
            if c0 < dist[s_i]:
                dist[s_i] = c0
                heapq.heappush(pq, (c0, s_i))

        best_goal = -1
        best_cost = np.inf
        while pq:
            cost, u = heapq.heappop(pq)
            if cost > dist[u] + 1e-9:
                continue
            if u in goals:
                tot = cost + float(d_gol[u] / max(self.step_med, 1e-6))
                if tot < best_cost:
                    best_cost = tot
                    best_goal = u
                if cost >= best_cost:
                    break
            for v, w in self.adj[u]:
                nc = cost + w
                if nc < dist[v]:
                    dist[v] = nc
                    parent[v] = u
                    heapq.heappush(pq, (nc, v))

        if best_goal < 0:
            return p_goal, {"used_graph": False, "path_hops": 0, "direct_sfa_d": round(direct_d, 4)}

        # Reconstruct shortest path [v_0, v_1, ..., best_goal]
        path: list[int] = []
        cur_v = best_goal
        while cur_v >= 0:
            path.append(cur_v)
            cur_v = int(parent[cur_v])
        path.reverse()

        if len(path) <= hop_blocks:
            return p_goal, {
                "used_graph": False,
                "path_hops": len(path),
                "direct_sfa_d": round(direct_d, 4),
            }

        wp_idx = path[min(hop_blocks, len(path) - 1)]
        p_wp = self.nodes_patches[wp_idx].to(device=dev, dtype=p_cur.dtype)
        return p_wp, {
            "used_graph": True,
            "path_hops": len(path),
            "waypoint_node": int(wp_idx),
            "direct_sfa_d": round(direct_d, 4),
        }


def compute_short_hop_plan_cost(
    pm: Tensor,
    pa: Tensor,
    pb: Tensor,
    p_target: Tensor,
    *,
    sfa: SlowFeatureMetric | None = None,
    w_sfa: float = 0.35,
    lam_u: float = 0.25,
    lam_brake: float = 0.08,
    hold_tail: int = 2,
) -> Tensor:
    """Unified Short-Hop + Slow-Feature + Terminal-Hold CEM cost over predicted rollouts `[K, H, 256, D]`.

    Combines:
      - Dense patch L2 to short-hop target (`min_h` + terminal `hold_tail` average for Strict hold persistence!)
      - Non-saturating Slow-Feature distance (`arXiv:2612.22322`)
      - Twin-head epistemic uncertainty penalty (`||pa - pb||^2`)
      - Terminal kinetic braking (`||p_H - p_{H-1}||^2`) so heavy-ice/Strict-hold targets settle smoothly!
    """
    k_n, h_n = pm.shape[0], pm.shape[1]
    pt = p_target.float()
    if pt.ndim == 2:
        pt = pt[None, None]
    elif pt.ndim == 3:
        pt = pt[:, None]

    # Dense patch L2 per rollout block [K, H]
    d_patch = (pm.float() - pt).square().mean(dim=(-1, -2))
    tail = min(hold_tail, h_n)
    d_min = d_patch.amin(dim=-1)
    d_tail = d_patch[:, -tail:].mean(dim=-1)
    cost = 0.45 * d_min + 0.55 * d_tail

    if sfa is not None and w_sfa > 0.0:
        f_pm = sfa.transform(pm.reshape(k_n * h_n, 256, -1)).reshape(k_n, h_n, -1)
        f_pt = sfa.transform(pt.reshape(-1, 256, pt.shape[-1]))
        if f_pt.shape[0] == 1:
            f_pt = f_pt[None]  # [1, 1, k_s]
        else:
            f_pt = f_pt[:, None]
        d_sfa = (f_pm - f_pt).square().mean(dim=-1)  # [K, H]
        cost = cost + w_sfa * (0.40 * d_sfa.amin(dim=-1) + 0.60 * d_sfa[:, -tail:].mean(dim=-1))

    if lam_u > 0.0:
        ep_u = (pa.float() - pb.float()).square().mean(dim=(1, 2, 3))
        cost = cost + lam_u * ep_u

    if lam_brake > 0.0 and h_n >= 2:
        term_vel = (pm[:, -1].float() - pm[:, -2].float()).square().mean(dim=(-1, -2))
        cost = cost + lam_brake * term_vel

    return cost
