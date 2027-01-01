"""Latent goal correction using the observed covariance of elite trajectories.

The model predicts how coherent action sequences move the embedding.
Solve a small damped least-squares problem in the span of those changes.
Use the result only to propose candidates. The original model must simulate
and score each of them normally. No gradient, new supervision or extra
model trajectories. The control permutes action/embedding correspondences.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

ACT_C, BLOCK, MAX_H = 8, 4, 8
PREFIX = 25
COUNT = 64
VARIANTS = ["base", "project", "permuted"]


def correction(actions, predicted, goal, weights, scrambled):
    # Use a single future time across the ensemble, so timing differences
    # are not mistaken for intervention effects.
    n = len(actions)
    assert n >= 16 and predicted.ndim == 3 and predicted.shape[0] == n
    u = actions.float().flatten(1)
    e = ((predicted.float() - goal.float()) * weights.float().sqrt()[None, :, None]).flatten(1)
    d = e - e.mean(0)
    k = (d @ d.T) / d.shape[1]
    normal = k + 0.25 * k.diag().mean().clamp_min(1.0e-6) * torch.eye(n, device=k.device)
    w = torch.linalg.solve(normal, (d @ e[:16].T) / d.shape[1]).T
    source = u - u.mean(0)
    if scrambled:
        source = source.roll(n // 2, 0)
    step = -w @ source
    # Limit extrapolation to the local action scale. Do not alter padding.
    radius = 2.0 * source.square().mean(1).mean().sqrt().clamp_min(0.02)
    step = step / (step.square().mean(1, keepdim=True).sqrt() / radius).clamp_min(1.0)
    strengths = step.new_tensor([0.25, 0.55, 1.0, 1.5])
    proposal = u[:16, None] + step[:, None] * strengths[None, :, None]
    return proposal.clamp(-1, 1).reshape(COUNT, *actions.shape[1:])


class Search:
    def __init__(self, base, variant):
        assert variant in VARIANTS
        self.base = base
        self.variant = variant
        self.updates = []

    def __getattr__(self, k):
        return getattr(self.base, k)

    # Adapted from ClearStrictShortHopPlanner.run_episode, v10 at sha256
    # 1504b9c7ac202fcdc7aa747ff9f0b6f3d6e5fff058453cdc416a90fcd42b72a0.
    # The only search edit is the final proposal replacement in refinement rounds.
    @torch.inference_mode()
    def run_episode(
        self,
        env,
        goal_rgb: np.ndarray,
        axes: int,
        budget: int,
        seed: int,
    ) -> tuple[bool, int, list[list[float]]]:
        dev = self.device
        gen = torch.Generator(device=dev).manual_seed(seed)
        mask = torch.zeros((1, ACT_C), device=dev)
        mask[0, :axes] = 1.0

        cur_rgb = env.render()
        use_geom = self.lam_geom > 0.0 and self.omni5.geom.is_calibrated()
        cur_t = torch.from_numpy(np.ascontiguousarray(cur_rgb))[None]
        gol_t = torch.from_numpy(np.ascontiguousarray(goal_rgb))[None]
        _, d_init = self.ssl.encode_rgb_world(torch.cat((cur_t, gol_t), dim=0))
        p_init = self.omni5.vision_disreg.encode_patches(d_init)
        p_cur, pg_final = p_init[:1], p_init[1:2]
        dg_ln = F.layer_norm(d_init[1:2].float(), (d_init.shape[-1],))
        gg_final = self.omni5.geom.measure_rgb(gol_t) if use_geom else None

        vel = torch.zeros_like(p_cur)
        prev_act_blk = torch.zeros((1, BLOCK, ACT_C), device=dev)
        res_ema = torch.zeros_like(p_cur[0])
        prev_elites = None
        last_n_exec = BLOCK
        actions_log: list[list[float]] = []
        p_hist: list[tuple[int, Tensor]] = [(0, p_cur)]
        best_dist = 1e9
        stuck, no_prog = 0, 0
        init_w_dist = max(float((p_cur[0].float() - pg_final[0].float()).square().mean().item()), 1e-4)
        solved = False
        first_hit = 0
        steps_used = 0

        while steps_used < budget and not solved:
            if self.graph is not None:
                p_wp, wp_info = self.graph.plan_waypoint(p_cur[0], pg_final[0], hop_blocks=self.hop_blocks)
                pg = p_wp[None]
                using_wp = bool(wp_info.get("used_graph", False))
            else:
                pg = pg_final
                using_wp = False

            cur_d = float((p_cur[0].float() - pg_final[0].float()).square().mean().item())
            if cur_d < best_dist - 0.005:
                best_dist = cur_d
                no_prog = 0
            else:
                no_prog += 1
            need_detour = (stuck >= 2) or (no_prog >= 3)

            rem_steps = max(BLOCK, budget - steps_used)
            rem_blocks = max(2, (rem_steps + BLOCK - 1) // BLOCK)
            if using_wp:
                h_blk = min(self.hop_blocks, self.base_horizon)
            elif need_detour and rem_blocks >= self.retry_horizon:
                h_blk = self.retry_horizon
            elif steps_used < 24:
                h_blk = min(MAX_H, self.base_horizon)
            elif steps_used < 40:
                h_blk = min(MAX_H, max(min(rem_blocks, self.base_horizon), 4))
            else:
                h_blk = min(MAX_H, rem_blocks)

            dist_ratio = cur_d / init_w_dist
            if using_wp or dist_ratio > 0.24:
                commit_steps = BLOCK
                eff_brake = 0.0
            elif dist_ratio > 0.12:
                commit_steps = 2
                eff_brake = 0.5 * self.lam_brake
            else:
                commit_steps = 1
                eff_brake = 1.5 * self.lam_brake

            diff0 = (p_cur[0].float() - pg[0].float()).square().mean(dim=-1)  # [256]
            w_patch = 0.20 + 0.80 * (diff0 / diff0.mean().clamp_min(1e-5))
            w_patch = w_patch / w_patch.mean().clamp_min(1e-5)

            w_geom = None
            if use_geom and gg_final is not None and not using_wp:
                g0 = self.omni5.geom.measure_rgb(torch.from_numpy(np.ascontiguousarray(cur_rgb))[None])
                gd = (g0 - gg_final).square()
                w_geom = 0.25 + 0.75 * (gd / gd.mean().clamp_min(1e-5))
                w_geom = w_geom / w_geom.mean().clamp_min(1e-5)

            k_n = self.k_samples
            parts: list[Tensor] = []
            used = 0
            k_fl = min(self.flow_samples, k_n // 2)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                h_frac_1 = torch.full((1,), float(h_blk) / float(MAX_H), device=dev)
                ctx_1 = self.omni5.flow.encode_context(p_cur, pg, vel, mask, h_frac_1, prev_act_blk)
                fl_samp = (
                    self.omni5.flow.sample(
                        ctx_1, mask, k=k_fl, steps=self.flow_steps, sigmas=(0.0, 0.45, 0.95, 1.55)
                    )[0, :, :h_blk]
                    .float()
                    .clamp(-1.0, 1.0)
                )
            parts.append(fl_samp)
            flow_anchor = fl_samp[: min(8, k_fl)].mean(dim=0)
            used += k_fl

            holds = torch.zeros((4, h_blk, BLOCK, ACT_C), device=dev)
            for j_b in range(1, 4):
                holds[j_b, : max(1, h_blk - 2)] = fl_samp[0, : max(1, h_blk - 2)] * (0.25 * j_b)
            parts.append(holds)
            used += 4

            if prev_elites is not None:
                n_ws = min(64, k_n - used)
                pe = prev_elites
                shift = min(last_n_exec, pe.shape[1] * BLOCK)
                flat_e = pe.reshape(pe.shape[0], pe.shape[1] * BLOCK, ACT_C)
                rem_f = flat_e[:, shift:]
                need_t = h_blk * BLOCK
                if rem_f.shape[1] >= need_t:
                    sh_f = rem_f[:, :need_t]
                else:
                    sh_f = torch.cat((rem_f, flat_e[:, -1:].expand(-1, need_t - rem_f.shape[1], -1)), dim=1)
                sh_blk = sh_f.reshape(pe.shape[0], h_blk, BLOCK, ACT_C)
                rep = (n_ws + pe.shape[0] - 1) // pe.shape[0]
                ws = sh_blk.repeat(rep, 1, 1, 1)[:n_ws]
                sig_ws = 0.45 if need_detour else 0.18
                noise_ws = self._smooth_noise(ws.shape, sig_ws, gen)
                noise_ws[: min(self.elites, n_ws)] = 0.0
                parts.append((ws + noise_ws).clamp(-1.0, 1.0))
                used += n_ws

            n_rem = k_n - used
            if n_rem > 0:
                n_loc = n_rem // 2
                n_wide = n_rem - n_loc
                anc = fl_samp[:1].expand(n_loc, h_blk, BLOCK, ACT_C)
                parts.append(
                    (anc + self._smooth_noise(anc.shape, 0.72 if need_detour else 0.38, gen)).clamp(-1.0, 1.0)
                )
                parts.append(
                    self._smooth_noise(
                        (n_wide, h_blk, BLOCK, ACT_C), 0.95 if need_detour else 0.75, gen
                    ).clamp(-1.0, 1.0)
                )

            cands = torch.cat(parts, dim=0) * mask[None, None, :]
            k_tot = cands.shape[0]
            p0_e = p_cur.expand(k_tot, -1, -1)
            v0_e = vel.expand(k_tot, -1, -1)
            m_e = mask.expand(k_tot, -1)
            res_corr = 0.25 * res_ema[None, None, :, :]

            elites = cands[: self.elites]
            best_cost = torch.zeros((self.elites,), device=dev)
            best_preds = p_cur[:, None].expand(self.elites, h_blk, -1, -1)
            best_h_idx = torch.zeros((self.elites,), dtype=torch.long, device=dev)

            for rd in range(self.cem_rounds):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    pm, pa, pb = self.omni5.world.rollout_twin(p0_e, v0_e, cands, m_e)
                preds = pm.float() + res_corr
                d_sp = (preds - pg.float()[:, None]).square().mean(dim=-1)
                d_w = (d_sp * w_patch[None, None, :]).mean(dim=-1)  # [K, H]
                d_min, h_min_i = d_w.min(dim=-1)
                cost = d_min + self.w_term * d_w[:, -1] + 0.08 * d_w.mean(dim=-1)

                if self.sfa is not None and self.lam_sfa > 0.0:
                    f_pm = self.sfa.transform(preds.reshape(k_tot * h_blk, 256, -1)).reshape(k_tot, h_blk, -1)
                    f_pg = self.sfa.transform(pg[0])[None, None]
                    d_sfa = (f_pm - f_pg).square().mean(dim=-1)
                    cost = cost + self.lam_sfa * (0.50 * d_sfa.amin(dim=-1) + 0.50 * d_sfa[:, -1])

                if use_geom and gg_final is not None and w_geom is not None and not using_wp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        g_hat = (
                            self.omni5.geom(preds.reshape(k_tot * h_blk, 256, -1))
                            .float()
                            .reshape(k_tot, h_blk, 192)
                        )
                    gd_h = ((g_hat - gg_final[:, None]).square() * w_geom[:, None]).mean(dim=-1)
                    cost = cost + self.lam_geom * (
                        gd_h.amin(dim=-1) + 0.45 * gd_h[:, -1] + 0.10 * gd_h.mean(dim=-1)
                    )

                ep_u = (pa.float() - pb.float()).square().mean(dim=(1, 2, 3))
                act_flat = cands.reshape(k_tot, h_blk * BLOCK, ACT_C)
                jitter = (act_flat[:, 1:] - act_flat[:, :-1]).square().mean(dim=(-1, -2))
                trust = (cands[:, :2] - flow_anchor[None, :2]).square().mean(dim=(-1, -2, -3))
                cost = cost + self.lam_u * ep_u + 0.008 * jitter + 0.006 * trust
                if eff_brake > 0.0 and h_blk >= 2 and not using_wp:
                    cost = cost + eff_brake * (preds[:, -1] - preds[:, -2]).square().mean(dim=(-1, -2))

                top_i = cost.argsort()[: self.elites]
                elites = cands[top_i]
                best_cost = cost[top_i]
                best_preds = preds[top_i]
                best_h_idx = h_min_i[top_i]
                if rd + 1 < self.cem_rounds:
                    we = torch.softmax(-12.0 * (best_cost - best_cost[:1]), dim=0)
                    mu = (elites * we[:, None, None, None]).sum(dim=0)
                    sd = (
                        (((elites - mu[None]).square() * we[:, None, None, None]).sum(dim=0))
                        .sqrt()
                        .clamp(0.06, 0.55)
                    )
                    n_k = min(8, self.elites)
                    n_new = k_tot - n_k
                    n_sm = (n_new * 2) // 3
                    n_ind = n_new - n_sm
                    c_sm = (
                        mu[None] + self._smooth_noise((n_sm, h_blk, BLOCK, ACT_C), 1.0, gen) * sd[None]
                    ).clamp(-1.0, 1.0)
                    c_ind = (
                        mu[None]
                        + torch.randn((n_ind, h_blk, BLOCK, ACT_C), generator=gen, device=dev) * sd[None]
                    ).clamp(-1.0, 1.0)
                    cands = torch.cat((elites[:n_k], c_sm, c_ind), dim=0) * mask[None, None, :]
                    if self.variant != "base" and steps_used >= PREFIX:
                        assert n_ind >= COUNT
                        common = best_preds[:, best_h_idx[0]]
                        proposed = correction(elites, common, pg, w_patch, self.variant == "permuted")
                        cands[-COUNT:] = proposed
                        self.updates.append([steps_used, rd])

            r_top = min(16, self.elites)
            final_score = best_cost[:r_top].clone()
            p_bt = best_preds[:r_top][torch.arange(r_top, device=dev), best_h_idx[:r_top]]
            if self.lam_dec > 0.0 and not using_wp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    dec_1024 = self.omni5.vision_disreg.decode_patches(p_bt).float()
                d_1024 = ((dec_1024 - dg_ln).square().mean(dim=-1) * w_patch[None, :]).mean(dim=-1)
                final_score = final_score + self.lam_dec * d_1024
            if self.lam_critic > 0.0:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    c_dist, _ = self.omni5.critic.distance(p_bt, pg.expand(r_top, -1, -1))
                final_score = final_score + self.lam_critic * c_dist.float()

            win_i = int(final_score.argmin().item())
            best_pred1 = best_preds[win_i, 0].detach()
            prev_elites = elites
            act_blk = elites[win_i, 0, :, :axes].detach().cpu().numpy().astype(np.float32)
            n_exec = min(commit_steps, budget - steps_used)
            last_n_exec = n_exec
            for t_s in range(n_exec):
                u = act_blk[t_s]
                actions_log.append(u.tolist())
                _, _, terminated, _, _ = env.step(u.astype(np.float64))
                steps_used += 1
                if terminated:
                    solved = True
                    first_hit = steps_used
                    break
            if solved or steps_used >= budget:
                break
            last4 = np.zeros((BLOCK, ACT_C), dtype=np.float32)
            tail_a = actions_log[-BLOCK:]
            last4[BLOCK - len(tail_a) :, :axes] = np.asarray(tail_a, dtype=np.float32)
            prev_act_blk = torch.from_numpy(last4)[None].to(dev)

            cur_rgb = env.render()
            _, d_nxt = self.ssl.encode_rgb_world(torch.from_numpy(np.ascontiguousarray(cur_rgb))[None])
            p_nxt = self.omni5.vision_disreg.encode_patches(d_nxt)
            if n_exec == BLOCK:
                res_ema = 0.70 * res_ema + 0.30 * (p_nxt[0].float() - best_pred1.float()).clamp(-0.35, 0.35)
            p_hist.append((steps_used, p_nxt))
            p_4ago = min(p_hist, key=lambda item: abs((steps_used - BLOCK) - item[0]))[1]
            vel = p_nxt - p_4ago
            dnorm = float(vel.square().mean().sqrt().item())
            stuck = stuck + 1 if dnorm < 0.04 else 0
            if len(p_hist) > 12:
                p_hist = p_hist[-12:]
            p_cur = p_nxt

        return solved, first_hit, actions_log
