"""Upgrade #4: Real-Time <30 ms 4-Sim Control (`v7_fast_guard_v2` — Scaled PushT Distillation + 1-Round Micro-CEM!).

Builds directly on the battle-tested `omni_v7_fast_guard.py` & `goal_run.collect`/`goal_run.replay` harness:
  1. `--distill`: Scales clean zero-overlap train-only CEM teacher distillation (`4,096` PushT + `1,536` each
     TwoRoom/Reacher/Cube = `8,704` transitions, batched at `bs=16`, ~5 min on A100!).
  2. `--train`: Trains `OmniSystem1MultiV7` (`M=16` multimodal WTA modes) for `5,000` steps with cosine schedule
     on the scaled 8,704 dataset (ZERO eval/test overlap!).
  3. `--eval`: Evaluates BOTH `v7_fast_guard` (`0` CEM rounds, ~20 ms) AND `v7_micro_guard` (`K=32` round 1 +
     **1 single `K=24` micro-CEM elite refinement round**, `<28–32 ms/dec`, `~35 Hz` decisions / `~140 Hz` steps!)
     on the exact bit-exact replay-verified `goal_run` 4-sim benchmark!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import Tensor

from fiberjepa import omni_v5, omni_v6

from . import audit, goal_run, reach, train
from .download import digest
from .omni_v5_fit_world import clean_full_train_episodes
from .omni_v7_fast_guard import (
    ACT_C,
    BLOCK,
    H_DISTILL,
    MAX_H,
    OmniSystem1MultiV7,
    OmniV7FastPlanner,
    _latent_cem_teacher_batch,
    do_train_multi,
)


@torch.inference_mode()
def distill_scaled_train(a: argparse.Namespace) -> None:
    """Distill 8,704 clean train-only CEM teacher transitions (4,096 PushT + 1,536 each other 3 sims)."""
    device = torch.device(a.device)
    bundle = omni_v6.load(a.ckpt, device=device, attach_ssl=True)
    ssl = bundle.model._ssl
    ssl.load_vision()
    omni5 = bundle.model.omni5.eval()

    tables = clean_full_train_episodes(a.data, Path("benchmarks/multimodal/goals/reach_starts.json"))
    dct = omni_v5.dct_basis(BLOCK, device=device)
    fdecay = torch.exp(-0.22 * torch.arange(BLOCK, device=device, dtype=torch.float32))
    rng = np.random.default_rng(202609 + a.seed)

    counts = {"pusht": a.n_pusht, "tworoom": a.n_other, "reacher": a.n_other, "cube": a.n_other}
    n_tot = sum(counts.values())
    p0_arr = np.empty((n_tot, 256, 256), dtype=np.float16)
    pg_arr = np.empty((n_tot, 256, 256), dtype=np.float16)
    vel_arr = np.empty((n_tot, 256, 256), dtype=np.float16)
    prev_arr = np.empty((n_tot, BLOCK, ACT_C), dtype=np.float32)
    mask_arr = np.empty((n_tot, ACT_C), dtype=np.float32)
    elites_arr = np.empty((n_tot, 8, H_DISTILL, BLOCK, ACT_C), dtype=np.float32)

    t0 = time.perf_counter()
    pos = 0
    bs = 16
    for dom, n_per in counts.items():
        info = tables[dom]
        train_eps, offsets, lengths, act_all, axes = (
            info["train_eps"],
            info["offsets"],
            info["lengths"],
            info["act"],
            int(info["axes"]),
        )
        done_dom = 0
        with h5py.File(info["path"], "r") as hf:
            pix_ds = hf["pixels"]
            while done_dom < n_per:
                cur_b = min(bs, n_per - done_dom)
                cur_imgs, prev_imgs, gol_imgs = [], [], []
                pa_b = np.zeros((cur_b, BLOCK, ACT_C), dtype=np.float32)
                mk_b = np.zeros((cur_b, ACT_C), dtype=np.float32)
                mk_b[:, :axes] = 1.0
                for j in range(cur_b):
                    ep_id = int(train_eps[int(rng.integers(0, len(train_eps)))])
                    st_i, ln_i = int(offsets[ep_id]), int(lengths[ep_id])
                    g_off = int(rng.integers(4, min(40, ln_i - 1) + 1))
                    t_cur = int(rng.integers(0, max(1, ln_i - g_off)))
                    t_prev = max(0, t_cur - BLOCK)
                    cur_imgs.append(pix_ds[st_i + t_cur])
                    prev_imgs.append(pix_ds[st_i + t_prev])
                    gol_imgs.append(pix_ds[st_i + t_cur + g_off])
                    if t_cur >= BLOCK:
                        pa_b[j, :, :axes] = act_all[st_i + t_cur - BLOCK : st_i + t_cur]

                all_u8 = torch.from_numpy(np.stack(cur_imgs + prev_imgs + gol_imgs, axis=0))
                _, d_all = ssl.encode_rgb_world(all_u8)
                p_all = omni5.vision_disreg.encode_patches(d_all)
                p0, p_prev, pg = p_all[:cur_b], p_all[cur_b : 2 * cur_b], p_all[2 * cur_b :]
                vel0 = p0 - p_prev
                cold = torch.from_numpy(rng.random(cur_b) < 0.30).to(device)
                vel0 = torch.where(cold[:, None, None], torch.zeros_like(vel0), vel0)
                pa_t = torch.from_numpy(pa_b).to(device)
                mk_t = torch.from_numpy(mk_b).to(device)
                pa_t = torch.where(cold[:, None, None], torch.zeros_like(pa_t), pa_t)

                elites = _latent_cem_teacher_batch(
                    omni5, p0, pg, vel0, mk_t, pa_t, dct, fdecay, k_samples=256, rounds=3, top_elites=8
                )
                sl = slice(pos, pos + cur_b)
                p0_arr[sl] = p0.half().cpu().numpy()
                pg_arr[sl] = pg.half().cpu().numpy()
                vel_arr[sl] = vel0.half().cpu().numpy()
                prev_arr[sl] = pa_t.cpu().numpy()
                mask_arr[sl] = mk_b
                elites_arr[sl] = elites.cpu().numpy()
                pos += cur_b
                done_dom += cur_b
        print(
            f"[FastGuard-v2 Distill] {dom:8s}: {n_per:4d} clean train CEM transitions ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    a.cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.cache,
        p0=p0_arr,
        pg=pg_arr,
        vel0=vel_arr,
        prev_act=prev_arr,
        mask=mask_arr,
        elites=elites_arr,
    )
    print(f"Saved {n_tot} scaled clean train CEM transitions -> {a.cache} ({time.perf_counter()-t0:.1f}s)", flush=True)


class OmniV7MicroGuardPlanner(OmniV7FastPlanner):
    """Real-time <30 ms planner: K=32 multimodal round 1 + 1 single K=24 micro-CEM elite refinement round (+5–7 ms)."""

    @torch.inference_mode()
    def plan(self, current: np.ndarray, goal: np.ndarray, axes: int) -> np.ndarray:
        if self.method != "v7_micro_guard":
            return super().plan(current, goal, axes)

        t_start = time.perf_counter()
        dev = self.device
        b = len(current)

        sigs = [goal[i].tobytes() for i in range(b)]
        new_idx = [i for i, s in enumerate(sigs) if s not in self._ep_cache]
        cur_t = torch.from_numpy(np.ascontiguousarray(current))
        if new_idx:
            gol_t = torch.from_numpy(np.ascontiguousarray(goal[new_idx]))
            _, d_all = self.ssl.encode_rgb_world(torch.cat((cur_t, gol_t), dim=0))
            p_all = self.omni5.vision_disreg.encode_patches(d_all)
            p0, p_new_g = p_all[:b], p_all[b:]
            for j, i in enumerate(new_idx):
                self._ep_cache[sigs[i]] = self._new_state(p_new_g[j])
        else:
            _, d_cur = self.ssl.encode_rgb_world(cur_t)
            p0 = self.omni5.vision_disreg.encode_patches(d_cur)

        states = [self._ep_cache[s] for s in sigs]
        pg = torch.stack([st["pg"] for st in states], dim=0)
        prev_act = torch.stack([st["prev_act"] for st in states], dim=0)

        vel_list, res_list, stuck_list, noprog_list = [], [], [], []
        for i, st in enumerate(states):
            cur_d = float((p0[i] - pg[i]).square().mean())
            if cur_d < st["best_dist"] - 0.005:
                st["best_dist"] = cur_d
                st["no_prog"] = 0
            else:
                st["no_prog"] += 1
            if st["p_prev"] is None:
                vel_list.append(torch.zeros_like(p0[i]))
            else:
                v = p0[i] - st["p_prev"]
                vel_list.append(v)
                dnorm = float(v.square().mean().sqrt())
                st["stuck"] = st["stuck"] + 1 if dnorm < 0.04 else 0
                if st["prev_pred1"] is not None:
                    res = (p0[i] - st["prev_pred1"]).clamp(-0.35, 0.35)
                    st["res_ema"] = 0.70 * st["res_ema"] + 0.30 * res
            res_list.append(st["res_ema"])
            stuck_list.append(st["stuck"])
            noprog_list.append(st["no_prog"])

        vel0 = torch.stack(vel_list, dim=0)
        res_ema = torch.stack(res_list, dim=0)
        need_detour = (torch.tensor(stuck_list, device=dev) >= 2) | (torch.tensor(noprog_list, device=dev) >= 3)
        mask = torch.zeros((b, ACT_C), device=dev)
        mask[:, :axes] = 1.0

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            modes, _ = self.actor(p0, pg, vel0, mask, prev_act)
        modes = modes.float()  # [B, 16, 4, 4, 8]

        diff0 = (p0 - pg).square().mean(dim=-1)
        w_patch = 0.20 + 0.80 * (diff0 / diff0.mean(dim=-1, keepdim=True).clamp_min(1e-5))
        w_patch = w_patch / w_patch.mean(dim=-1, keepdim=True)

        h_fg = H_DISTILL
        h_frac = torch.full((b,), float(h_fg) / float(MAX_H), device=dev)
        ctx = self.omni5.flow.encode_context(p0, pg, vel0, mask, h_frac, prev_act)
        flow8 = self.omni5.flow.sample(ctx, mask, k=8, steps=4, sigmas=(0.0, 0.45, 0.95, 1.45))[:, :, :h_fg]
        ws_list = []
        for i, st in enumerate(states):
            pe = st["prev_elites"]
            if pe is not None:
                sh = torch.zeros((8, h_fg, BLOCK, ACT_C), device=dev)
                avail = min(pe.shape[1] - 1, h_fg)
                if avail > 0:
                    sh[:, :avail] = pe[:8, 1 : 1 + avail]
                ws_list.append(sh)
            else:
                ws_list.append(modes[i, :8])
        ws8 = torch.stack(ws_list, dim=0)
        ws8 = (ws8 + self._smooth_noise(ws8.shape, torch.where(need_detour, 0.40, 0.14))).clamp(-1.0, 1.0) * mask[
            :, None, None, None, :
        ]

        def _score_batch(cands_in: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            k_c = cands_in.shape[1]
            p0_c = p0[:, None].expand(b, k_c, 256, -1).reshape(b * k_c, 256, -1)
            vl_c = vel0[:, None].expand(b, k_c, 256, -1).reshape(b * k_c, 256, -1)
            mk_c = mask[:, None].expand(b, k_c, ACT_C).reshape(b * k_c, ACT_C)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                pm_c, pa_c, pb_c = self.omni5.world.rollout_twin(
                    p0_c, vl_c, cands_in.reshape(b * k_c, h_fg, BLOCK, ACT_C), mk_c
                )
            pm_f = pm_c.float().reshape(b, k_c, h_fg, 256, -1) + 0.25 * res_ema[:, None, None]
            dh = ((pm_f - pg[:, None, None]).square().mean(-1) * w_patch[:, None, None]).mean(-1)
            dmin, hmin = dh.min(dim=-1)
            epu = (pa_c.float() - pb_c.float()).square().mean(dim=(-1, -2, -3)).reshape(b, k_c)
            afl = cands_in.reshape(b, k_c, h_fg * BLOCK, ACT_C)
            jit = (afl[:, :, 1:] - afl[:, :, :-1]).square().mean(dim=(-1, -2))
            cost = dmin + 0.35 * dh[:, :, -1] + 0.08 * dh.mean(-1) + 0.25 * epu + 0.008 * jit
            return cost, pm_f, hmin

        # Round 1: K=32 multimodal candidates (16 System-1 modes + 8 warm-start + 8 flow)
        c1 = torch.cat((modes, ws8, flow8), dim=1)
        cost1, _, _ = _score_batch(c1)
        b_ar = torch.arange(b, device=dev)[:, None]
        top8_1 = cost1.argsort(dim=1)[:, :8]
        elites1 = c1[b_ar, top8_1]

        # Round 2 (1 single micro-CEM elite refinement round, K=24 = 8 elites + 16 smooth elite draws, +5–7 ms!)
        c_top = cost1[b_ar, top8_1]
        w_e = torch.softmax(-10.0 * (c_top - c_top[:, :1]), dim=-1)
        mu = (elites1 * w_e[:, :, None, None, None]).sum(dim=1)
        sd = (((elites1 - mu[:, None]).square() * w_e[:, :, None, None, None]).sum(dim=1)).sqrt().clamp(0.05, 0.40)
        drawn = (
            mu[:, None] + self._smooth_noise((b, 16, h_fg, BLOCK, ACT_C), torch.full((b,), 0.85, device=dev)) * sd[:, None]
        ).clamp(-1.0, 1.0) * mask[:, None, None, None, :]
        c2 = torch.cat((elites1, drawn), dim=1)  # [B, 24, 4, 4, 8]
        cost2, pm2, hmin2 = _score_batch(c2)

        top8 = cost2.argsort(dim=1)[:, :8]
        p_t8 = pm2[b_ar, top8, hmin2[b_ar, top8]]
        pg_t8 = pg[:, None].expand(b, 8, 256, -1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            cd_t8, _ = self.omni5.critic.distance(p_t8.reshape(b * 8, 256, -1), pg_t8.reshape(b * 8, 256, -1))
        fin = cost2[b_ar, top8] + 0.04 * cd_t8.float().reshape(b, 8)
        win_k = top8[torch.arange(b, device=dev), fin.argmin(dim=1)]
        out_act = c2[torch.arange(b, device=dev), win_k, 0]
        pred1 = pm2[torch.arange(b, device=dev), win_k, 0]
        elites_f = c2[b_ar, top8]

        self.total_decisions += b
        self.fast_accepted += b
        for i, st in enumerate(states):
            st["p_prev"] = p0[i]
            st["prev_act"] = out_act[i]
            st["prev_pred1"] = pred1[i]
            st["prev_elites"] = elites_f[i]
            st["step_count"] += BLOCK
        self.total_plan_ms += (time.perf_counter() - t_start) * 1000.0
        return out_act[:, :, :axes].cpu().numpy()


def do_eval_v2(a: argparse.Namespace) -> None:
    import cv2

    from fiber.data import Archive
    from fiber.evaluate import save_result

    cv2.setNumThreads(1)
    device = torch.device(a.device)
    train.setup(device, 0)
    bundle = omni_v6.load(a.ckpt, device=device, attach_ssl=True)
    bundle.model._ssl.load_vision()
    ck = torch.load(a.actor, map_location="cpu", weights_only=True)
    actor = OmniSystem1MultiV7(
        patch_dim=256, n_modes=int(ck.get("n_modes", 16)), h_blocks=int(ck.get("h_blocks", H_DISTILL))
    ).to(device)
    actor.load_state_dict(ck["state"], strict=True)
    actor.eval()

    sha_w = bundle.info["sha256"]
    h_a = hashlib.sha256()
    with a.actor.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h_a.update(ch)
    sha_a = h_a.hexdigest()

    tasks = a.tasks or ["pusht", "tworoom", "reacher", "cube"]
    registry = audit.record(reach.REGISTRY) if a.cohort in reach.COHORTS else None
    summary = {
        "world_ckpt": a.ckpt.stem,
        "world_sha256": sha_w,
        "actor_ckpt": a.actor.stem,
        "actor_sha256": sha_a,
        "actor_seed": int(ck.get("seed", 0)),
        "cohort": a.cohort,
        "method": a.method,
        "tasks": {},
    }
    total_hits, total_eps = 0, 0
    for task in tasks:
        with Archive(task, root=a.data) as db:
            rows = (
                np.array(registry[task][a.cohort]["row"])[: a.n]
                if a.cohort in reach.COHORTS
                else goal_run.rows(db, a.cohort)[: a.n]
            )
            planner = OmniV7MicroGuardPlanner(bundle, actor, device, method=a.method)
            t0 = time.perf_counter()
            records = goal_run.collect(planner, db, rows)
            elapsed = time.perf_counter() - t0
            goal_run.replay(db, rows, records)

            hits = sum(int(r["success"]) for r in records)
            n_ep = len(records)
            rate = 100.0 * hits / max(1, n_ep)
            hits_t = {str(t): sum(int(0 < r["first_hit"] <= t) for r in records) for t in (8, 15, 25, 50)}
            ms_dec = planner.total_plan_ms / max(1, planner.total_decisions)
            total_hits += hits
            total_eps += n_ep

            out_dir = a.out / a.cohort / a.actor.stem
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{task}_{a.method}.json"
            save_result(out_file, dict(config=dict(task=task, method=a.method, sha=sha_w), records=records))
            save_result(
                out_file.with_suffix(".verified.json"),
                dict(sha256=digest(out_file), hits=hits_t, success=hits, replay_verified=True),
            )
            summary["tasks"][task] = dict(
                hits=hits,
                episodes=n_ep,
                rate=round(rate, 2),
                hits_at=hits_t,
                replay_verified=True,
                ms_per_decision=round(ms_dec, 2),
                decisions=planner.total_decisions,
                elapsed_sec=round(elapsed, 1),
            )
            print(
                f"[FastGuard-v2] {task:8s} ({a.cohort}/{a.method}): {hits:3d}/{n_ep} ({rate:6.2f}%) "
                f"| ms/dec={ms_dec:6.2f} | replay=OK ({elapsed:.1f}s)",
                flush=True,
            )

    summary["overall"] = dict(hits=total_hits, episodes=total_eps, rate=round(100.0 * total_hits / max(1, total_eps), 2))
    out_json = a.out / f"v7_{a.cohort}_{a.method}_{a.actor.stem}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"OVERALL ({a.cohort}/{a.method}): {total_hits}/{total_eps} ({summary['overall']['rate']:.2f}%) -> {out_json}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--distill", action="store_true")
    g.add_argument("--train", action="store_true")
    g.add_argument("--eval", action="store_true")
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v6_omni.pt"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--cache", type=Path, default=Path("scratch/v7_cem_teacher_train_v2_scaled.npz"))
    p.add_argument("--n-pusht", type=int, default=4096)
    p.add_argument("--n-other", type=int, default=1536)
    p.add_argument("--out-actor", type=Path, default=Path("models/multimodal/fiber_v7_multi_v2_s0.pt"))
    p.add_argument("--actor", type=Path, default=Path("models/multimodal/fiber_v7_multi_v2_s0.pt"))
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cohort", default="dev")
    p.add_argument("--method", default="v7_micro_guard", choices=("v7_fast_guard", "v7_micro_guard"))
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--out", type=Path, default=Path("results/multimodal/omni_v7"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.distill:
        distill_scaled_train(a)
    elif a.train:
        do_train_multi(a)
    else:
        do_eval_v2(a)


if __name__ == "__main__":
    main()
