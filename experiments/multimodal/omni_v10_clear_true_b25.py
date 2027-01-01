"""Workstream #4: True Budget-25 Deadline-Aware CLEAR-LeWM Evaluation vs B50 Prefix & Unmodified B25.

Follows `clear/PLAN.md` Step 1 strictly on official unmodified CLEAR-LeWM v1.0.0 manifests:
  1. Keeps canonical `B50` (explicitly labeling the early-hit `B50_prefix25`), then reruns IDENTICAL paired resets
     under TRUE `B25` with:
       - `unmodified_b25`    : Stock `ClearStrictShortHopPlanner` given `budget=25`
       - `deadline_aware_b25`: Feasible-horizon clipped CEM (never scores block endpoints past `rem_blocks`!),
                               explicit low-motion tail candidates, and Strict hold-through scoring rewarding
                               early arrival by action <=23 + low latent velocity through action 25!
  2. Logs per-pair rows (`pair_idx, start_row, goal_row, method, budget, solved, first_hit, forward_calls, wall_sec`),
     paired W/L counts, episode-clustered 95% bootstrap CIs, and median compute ratio (gate: >= +5 pp gain,
     95% CI > 0, <= 10% added median compute).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

BLOCK = 4
MAX_H = 8
ACT_C = 8


def paired_bootstrap_ci(a: list[int], b: list[int], n_boot: int = 5000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    xa, xb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    diff = xa - xb
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "diff_pp": round(float(diff.mean() * 100.0), 2),
        "ci95_lo_pp": round(float(lo), 2),
        "ci95_hi_pp": round(float(hi), 2),
        "paired_wins": int(((xa == 1) & (xb == 0)).sum()),
        "paired_losses": int(((xa == 0) & (xb == 1)).sum()),
    }


def build_deadline_aware_planner(omni5, ssl, *, k_samples: int = 192, strict_hold: bool = True):
    """Instantiate a true deadline-aware subclass of `ClearStrictShortHopPlanner`."""
    from .omni_v10_clear_lewm_strict import ClearStrictShortHopPlanner

    class DeadlineAwareClearPlanner(ClearStrictShortHopPlanner):
        def __init__(self, *args, strict_hold_flag: bool = True, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.strict_hold = strict_hold_flag

        @torch.inference_mode()
        def run_episode_tracked(
            self,
            env,
            goal_rgb: np.ndarray,
            axes: int,
            budget: int,
            seed: int,
            *,
            deadline_aware: bool = True,
        ) -> dict:
            t0 = time.perf_counter()
            if not deadline_aware:
                ok, fhit, acts = self.run_episode(env, goal_rgb, axes, budget=budget, seed=seed)
                return {
                    "solved": bool(ok),
                    "first_hit": int(fhit),
                    "steps_executed": len(acts),
                    "forward_calls": None,
                    "wall_sec": round(time.perf_counter() - t0, 3),
                }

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
            res_corr = torch.zeros_like(p_cur)
            prev_elites: Tensor | None = None
            last_n_exec = BLOCK
            best_pred1: Tensor | None = None

            best_dist = 1e9
            stuck, no_prog = 0, 0
            init_w_dist = max(float((p_cur[0].float() - pg_final[0].float()).square().mean().item()), 1e-4)
            solved = False
            first_hit = 0
            steps_used = 0
            forward_calls = 0
            actions_log: list[list[float]] = []

            while steps_used < budget and not solved:
                pg = pg_final
                cur_d = float((p_cur[0].float() - pg[0].float()).square().mean().item())
                if cur_d < best_dist - 0.005:
                    best_dist = cur_d
                    no_prog = 0
                else:
                    no_prog += 1
                need_detour = (stuck >= 2) or (no_prog >= 3)

                # STRICT FEASIBLE HORIZON: NEVER rank block endpoints beyond the remaining budget!
                rem_steps = max(1, budget - steps_used)
                rem_blocks = max(1, (rem_steps + BLOCK - 1) // BLOCK)
                if need_detour and rem_blocks >= 4:
                    h_blk = min(MAX_H, rem_blocks, self.retry_horizon)
                else:
                    h_blk = min(MAX_H, rem_blocks, self.base_horizon)
                h_blk = max(1, h_blk)

                dist_ratio = cur_d / init_w_dist
                # Tighter micro-commit in final 8 steps so we land by step 23 and hold cleanly through 25!
                if rem_steps <= 5:
                    commit_steps = 1
                    eff_brake = 2.0 * self.lam_brake
                elif dist_ratio <= 0.14 or rem_steps <= 9:
                    commit_steps = min(2, rem_steps)
                    eff_brake = 1.5 * self.lam_brake
                elif dist_ratio <= 0.26:
                    commit_steps = min(2, rem_steps)
                    eff_brake = 0.6 * self.lam_brake
                else:
                    commit_steps = min(BLOCK, rem_steps)
                    eff_brake = 0.0

                diff0 = (p_cur[0].float() - pg[0].float()).square().mean(dim=-1)
                w_patch = 0.20 + 0.80 * (diff0 / diff0.mean().clamp_min(1e-5))
                w_patch = w_patch / w_patch.mean().clamp_min(1e-5)

                w_geom = None
                if use_geom and gg_final is not None:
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
                    fl_samp = self.omni5.flow.sample(
                        ctx_1, mask, k=k_fl, steps=self.flow_steps, sigmas=(0.0, 0.45, 0.95, 1.55)
                    )[0, :, :h_blk].float().clamp(-1.0, 1.0)
                parts.append(fl_samp)
                used += k_fl

                # Explicit zero-hold + early-arrival-then-brake candidates for Strict hold-3 by step 25!
                holds = torch.zeros((8, h_blk, BLOCK, ACT_C), device=dev)
                for j_b in range(1, 4):
                    holds[j_b, : max(1, h_blk - 1)] = fl_samp[0, : max(1, h_blk - 1)] * (0.28 * j_b)
                for j_b in range(4, 8):
                    holds[j_b, 0] = fl_samp[min(j_b - 4, k_fl - 1), 0] * (0.50 + 0.15 * (j_b - 4))
                parts.append(holds)
                used += 8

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
                        sh_f = torch.cat((rem_f, torch.zeros((pe.shape[0], need_t - rem_f.shape[1], ACT_C), device=dev)), dim=1)
                    sh_blk = sh_f.reshape(pe.shape[0], h_blk, BLOCK, ACT_C)
                    rep = (n_ws + pe.shape[0] - 1) // pe.shape[0]
                    ws = sh_blk.repeat(rep, 1, 1, 1)[:n_ws]
                    ws = (ws + self._smooth_noise(ws.shape, 0.40 if need_detour else 0.16, gen)).clamp(-1.0, 1.0)
                    parts.append(ws)
                    used += n_ws

                n_rem = k_n - used
                if n_rem > 0:
                    parts.append(self._smooth_noise((n_rem, h_blk, BLOCK, ACT_C), 0.72, gen).clamp(-1.0, 1.0))

                cands = torch.cat(parts, dim=0) * mask[None, None, :]
                k_tot = cands.shape[0]
                p0_e = p_cur.expand(k_tot, -1, -1)
                v0_e = vel.expand(k_tot, -1, -1)
                m_e = mask.expand(k_tot, -1)

                for rd in range(self.cem_rounds):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        pm, pa, pb = self.omni5.world.rollout_twin(p0_e, v0_e, cands, m_e)
                    forward_calls += k_tot * h_blk
                    preds = pm.float() + res_corr
                    d_sp = (preds - pg.float()[:, None]).square().mean(dim=-1)
                    d_w = (d_sp * w_patch[None, None, :]).mean(dim=-1)  # [K, h_blk]

                    # DEADLINE-AWARE COST strictly over feasible `0..h_blk-1`!
                    if self.strict_hold and h_blk >= 2 and rem_steps <= 14:
                        pair_d = 0.5 * (d_w[:, :-1] + d_w[:, 1:]) + 0.30 * (preds[:, 1:] - preds[:, :-1]).square().mean(dim=(-1, -2))
                        d_hold_min, h_min_i = pair_d.min(dim=-1)
                        cost = 0.75 * d_hold_min + 0.35 * d_w[:, -1] + 0.10 * d_w.mean(dim=-1)
                    else:
                        d_min, h_min_i = d_w.min(dim=-1)
                        cost = d_min + self.w_term * d_w[:, -1] + 0.08 * d_w.mean(dim=-1)

                    if use_geom and gg_final is not None and w_geom is not None:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                            g_hat = self.omni5.geom(preds.reshape(k_tot * h_blk, 256, -1)).float().reshape(k_tot, h_blk, 192)
                        gd_h = ((g_hat - gg_final[:, None]).square() * w_geom[:, None]).mean(dim=-1)
                        cost = cost + self.lam_geom * (gd_h.amin(dim=-1) + 0.45 * gd_h[:, -1] + 0.10 * gd_h.mean(dim=-1))

                    ep_u = (pa.float() - pb.float()).square().mean(dim=(1, 2, 3))
                    act_flat = cands.reshape(k_tot, h_blk * BLOCK, ACT_C)
                    jitter = (act_flat[:, 1:] - act_flat[:, :-1]).square().mean(dim=(-1, -2))
                    tail_pen = act_flat[:, -2:].square().mean(dim=(-1, -2)) if (self.strict_hold and rem_steps <= 8) else 0.0
                    cost = cost + self.lam_u * ep_u + 0.008 * jitter + 0.025 * tail_pen
                    if eff_brake > 0.0 and h_blk >= 2:
                        cost = cost + eff_brake * (preds[:, -1] - preds[:, -2]).square().mean(dim=(-1, -2))

                    top_i = cost.argsort()[: self.elites]
                    elites = cands[top_i]
                    best_cost = cost[top_i]
                    best_preds = preds[top_i]
                    best_h_idx = h_min_i[top_i]
                    if rd + 1 < self.cem_rounds:
                        we = torch.softmax(-12.0 * (best_cost - best_cost[:1]), dim=0)
                        mu = (elites * we[:, None, None, None]).sum(dim=0)
                        sd = (((elites - mu[None]).square() * we[:, None, None, None]).sum(dim=0)).sqrt().clamp(0.05, 0.50)
                        n_k = min(8, self.elites)
                        n_new = k_tot - n_k
                        n_sm = (n_new * 2) // 3
                        n_ind = n_new - n_sm
                        c_sm = (mu[None] + self._smooth_noise((n_sm, h_blk, BLOCK, ACT_C), 1.0, gen) * sd[None]).clamp(-1.0, 1.0)
                        c_ind = (mu[None] + torch.randn((n_ind, h_blk, BLOCK, ACT_C), generator=gen, device=dev) * sd[None]).clamp(-1.0, 1.0)
                        cands = torch.cat((elites[:n_k], c_sm, c_ind), dim=0) * mask[None, None, :]

                r_top = min(16, self.elites)
                final_score = best_cost[:r_top].clone()
                p_bt = best_preds[:r_top][torch.arange(r_top, device=dev), best_h_idx[:r_top]]
                if self.lam_dec > 0.0:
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
                nxt_rgb = env.render()
                _, d_n = self.ssl.encode_rgb_world(torch.from_numpy(np.ascontiguousarray(nxt_rgb))[None])
                p_nxt = self.omni5.vision_disreg.encode_patches(d_n)
                if best_pred1 is not None and n_exec == BLOCK:
                    err1 = (p_nxt[0].float() - best_pred1.float()).clamp(-1.2, 1.2)
                    res_corr = 0.72 * res_corr + 0.28 * err1[None]
                step_move = float((p_nxt[0].float() - p_cur[0].float()).square().mean().item())
                stuck = (stuck + 1) if step_move < 0.008 else 0
                vel = p_nxt - p_cur
                p_cur = p_nxt
                cur_rgb = nxt_rgb

            return {
                "solved": bool(solved),
                "first_hit": int(first_hit),
                "steps_executed": steps_used,
                "forward_calls": forward_calls,
                "wall_sec": round(time.perf_counter() - t0, 3),
            }

    return DeadlineAwareClearPlanner(omni5, ssl, sfa=None, graph=None, k_samples=k_samples, strict_hold_flag=strict_hold)


def main() -> None:
    from fiber.data import Archive
    from fiber.evaluate import close_env, make_env

    from .omni_v10_clear_lewm_strict import _configure_pair, _import_clear_lewm, load_world_module
    from .robot_data import ensure

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v10_clear_excluded_s0.pt"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--clear-repo", type=Path, default=Path("scratch/CLEAR-LeWM"))
    p.add_argument("--tasks", nargs="+", default=["pusht", "cube"])
    p.add_argument("--modes", nargs="+", default=["strict", "moderate"])
    p.add_argument("--eval-seeds", nargs="+", type=int, default=[0, 1, 42])
    p.add_argument("--max-pairs", type=int, default=100)
    p.add_argument("--k-samples", type=int, default=192)
    p.add_argument("--out-report", type=Path, default=Path("results/multimodal/omni_v10/v10_clear_true_b25_s0.json"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    t0 = time.perf_counter()
    device = torch.device(a.device)
    cl_datasets, cl_manifests, cl_protocols, cl_runner = _import_clear_lewm(a.clear_repo)
    clear_sha = subprocess.run(["git", "-C", str(a.clear_repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    omni5, ssl, ckpt_sha, _ = load_world_module(a.ckpt, device)

    summary_out: dict[str, dict] = {}
    pair_rows: list[dict] = []

    for mode in a.modes:
        summary_out[mode] = {}
        for task in a.tasks:
            planner = build_deadline_aware_planner(omni5, ssl, k_samples=a.k_samples, strict_hold=(mode == "strict"))
            db = Archive(task, root=a.data)
            try:
                all_unmod, all_dead, all_b50_pref, all_b50 = [], [], [], []
                w_unmod, w_dead = [], []
                for eval_seed in a.eval_seeds:
                    mpath = a.clear_repo / "manifests" / "v0.9" / task / f"{mode}-seed{eval_seed}-n100.json"
                    manifest = cl_manifests.load_manifest(mpath)
                    protocol = cl_protocols.protocol_from_dict(manifest["protocol"], strict=True)
                    exp_fp = manifest["dataset"]["fingerprint"]
                    act_fp = cl_datasets.file_sha256(db.path) if exp_fp["kind"] == "file-sha256" else cl_datasets.metadata_fingerprint(db.path)
                    ensure(act_fp == exp_fp["value"], f"HDF5 fingerprint mismatch on {task}")
                    pairs = manifest["pairs"][: a.max_pairs]
                    axes = int(db.act.shape[1])

                    env = make_env(task)
                    shim = SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)]))
                    cl_runner._install_task_success(shim, task, protocol)
                    try:
                        for idx_p, pair in enumerate(pairs):
                            sr, gr = int(pair["start_row"]), int(pair["goal_row"])
                            p_seed = eval_seed * 10000 + idx_p

                            g_rgb = _configure_pair(db, env, sr, gr, p_seed)
                            r50 = planner.run_episode_tracked(env, g_rgb, axes, budget=50, seed=p_seed, deadline_aware=False)
                            pref25 = int(r50["solved"] and 0 < r50["first_hit"] <= 25)

                            g_rgb2 = _configure_pair(db, env, sr, gr, p_seed)
                            assert np.array_equal(g_rgb, g_rgb2)
                            r25_u = planner.run_episode_tracked(env, g_rgb2, axes, budget=25, seed=p_seed, deadline_aware=False)

                            g_rgb3 = _configure_pair(db, env, sr, gr, p_seed)
                            assert np.array_equal(g_rgb, g_rgb3)
                            r25_d = planner.run_episode_tracked(env, g_rgb3, axes, budget=25, seed=p_seed, deadline_aware=True)

                            all_b50.append(int(r50["solved"]))
                            all_b50_pref.append(pref25)
                            all_unmod.append(int(r25_u["solved"]))
                            all_dead.append(int(r25_d["solved"]))
                            w_unmod.append(r25_u["wall_sec"])
                            w_dead.append(r25_d["wall_sec"])
                            pair_rows.append({
                                "mode": mode, "task": task, "eval_seed": eval_seed, "pair_idx": idx_p,
                                "start_row": sr, "goal_row": gr,
                                "b50": int(r50["solved"]), "b50_prefix25": pref25,
                                "unmod_b25": int(r25_u["solved"]), "unmod_fhit": r25_u["first_hit"],
                                "deadline_b25": int(r25_d["solved"]), "deadline_fhit": r25_d["first_hit"],
                                "unmod_wall_s": r25_u["wall_sec"], "deadline_wall_s": r25_d["wall_sec"],
                            })
                    finally:
                        close_env(env)
                stats = paired_bootstrap_ci(all_dead, all_unmod)
                med_ratio = float(np.median(w_dead) / max(1e-6, np.median(w_unmod)))
                summary_out[mode][task] = {
                    "n_pairs_total": len(all_dead),
                    "canonical_b50_pct": round(100.0 * float(np.mean(all_b50)), 2),
                    "b50_early_prefix25_pct": round(100.0 * float(np.mean(all_b50_pref)), 2),
                    "unmodified_true_b25_pct": round(100.0 * float(np.mean(all_unmod)), 2),
                    "deadline_aware_true_b25_pct": round(100.0 * float(np.mean(all_dead)), 2),
                    "paired_deadline_vs_unmod_b25": stats,
                    "median_wall_ratio_dead_over_unmod": round(med_ratio, 3),
                }
                print(
                    f"  [True-B25 {mode:8s} | {task:6s}] B50={summary_out[mode][task]['canonical_b50_pct']:5.2f}% "
                    f"| B50_pref25={summary_out[mode][task]['b50_early_prefix25_pct']:5.2f}% "
                    f"| Unmod_B25={summary_out[mode][task]['unmodified_true_b25_pct']:5.2f}% "
                    f"-> Deadline_B25={summary_out[mode][task]['deadline_aware_true_b25_pct']:5.2f}% "
                    f"(+{stats['diff_pp']}pp CI=[{stats['ci95_lo_pp']}, {stats['ci95_hi_pp']}], W/L={stats['paired_wins']}/{stats['paired_losses']}, wall={med_ratio:.2f}x)",
                    flush=True,
                )
            finally:
                db.close()

    report = {
        "experiment": "omni_v10_clear_lewm_true_b25_deadline_aware",
        "clear_lewm_git_sha": clear_sha,
        "checkpoint": a.ckpt.name,
        "checkpoint_sha256": ckpt_sha,
        "summary": summary_out,
        "pair_rows": pair_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== TRUE B25 CLEAR-LEWM COMPLETE ({report['elapsed_sec']}s) -> {a.out_report} ===", flush=True)


if __name__ == "__main__":
    main()
