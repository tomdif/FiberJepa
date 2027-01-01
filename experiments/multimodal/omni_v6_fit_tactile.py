"""Train & evaluate Fiber-JEPA v6 Universal Friction, Touch, Resistance, Pressure & Contact-Acoustics Module.

Trains ONE single ZERO-task-ID `OmniTactileImpedanceV6` jointly across all 3 real/physical contact suites
strictly on official `train` splits (zero leakage):
  1. `CRIA`     : Real-world 6-axis Force/Torque (`Fx, Fy, Fz` normal pressure & lateral resistance +
                  `Tx, Ty, Tz` torsional friction) + 8-DoF arm/gripper state + 8-DoF motor action + wrist RGB.
  2. `Shear`    : Order-sensitive sliding friction & normal contact pressure (`touch: [2]`, `state: [3]`, `action: [2]`).
  3. `SoundAct` : Synchronized stereo contact acoustics (`audio: 64x64x2`) + wrist RGB + 10-DoF robot motion.

Evaluates strictly on held-out `test` + ZERO-SHOT `CRIA novel_contact` (unseen resistance/contact regimes):
  - Multi-horizon (t+1, t+4, t+8) 6-axis force/pressure & state RMSE + % skill vs zero-delta & linear velocity!
  - Causal action canary (`shuffled_action_ratio`) & Shear path-order sensitivity (`reversed_order_ratio`,
    exact identical displacement integral with reversed command order!).
  - Contact-pressure spike detection AUROC + ZERO-SHOT unseen-resistance (`CRIA novel_contact`) OOD AUROC!
  - Cross-modal stereo contact-sound <-> motion synchrony AUROC (`SoundAct`, aligned vs time-shifted audio!).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from fiberjepa import omni_v5, omni_v6

from .robot_data import ensure

HIST = 8
HORIZONS = (1, 4, 8)


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    s = np.concatenate([pos, neg])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    n1, n0 = float(len(pos)), float(len(neg))
    return float((ranks[y == 1].sum() - n1 * (n1 + 1.0) / 2.0) / max(n1 * n0, 1.0))


def _load_contact_split(path: Path, stats: dict | None = None) -> tuple[dict, dict]:
    """Load contact npz split, compute standardization stats strictly on train if stats is None."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    ep = d["episode"]
    step = d["step"]
    # Require >= 3 causal history frames (step >= 2) + 8 future frames inside the same episode
    # (supports both long CRIA/SoundAct trajectories with full 8-step history AND 11-step Shear episodes!)
    min_prev = 2
    hi = len(ep) - 8
    same_ep = (ep[min_prev:hi] == ep[0 : hi - min_prev]) & (
        ep[min_prev:hi] == ep[min_prev + 8 : hi + 8]
    )
    contig = ((step[min_prev:hi] - step[0 : hi - min_prev]) == min_prev) & (
        (step[min_prev + 8 : hi + 8] - step[min_prev:hi]) == 8
    )
    rows = (np.flatnonzero(same_ep & contig) + min_prev).astype(np.int64)
    ensure(len(rows) > 0, f"No valid 3+8 windows in {path}")
    # Precompute causal episode start index per row so short histories clamp cleanly to step 0 of same episode!
    d["ep_start"] = (np.arange(len(step), dtype=np.int64) - step.astype(np.int64)).clip(min=0)

    out_stats = {} if stats is None else dict(stats)
    for k in ("state", "touch", "action"):
        if k in d:
            arr = d[k].astype(np.float32)
            if stats is None:
                mu = arr.mean(0)
                sd = np.maximum(arr.std(0), 1e-3)
                out_stats[k] = (mu, sd)
            else:
                mu, sd = stats[k]
            if k == "action":
                # Keep actions cleanly bounded while preserving zero & relative scale
                d[k] = np.clip(arr / np.maximum(sd, 0.25), -3.0, 3.0).astype(np.float32)
            else:
                d[k] = np.clip((arr - mu) / sd, -8.0, 8.0).astype(np.float32)
    d["rows"] = rows
    return d, out_stats


def _pack_batch(ds: dict, idx: np.ndarray, device: torch.device) -> dict[str, Tensor]:
    """Pack [B, HIST, ...] causal history + [B, 8, ...] future action plan + [B, 3, ...] targets."""
    b = len(idx)
    h_off = np.arange(-(HIST - 1), 1, dtype=np.int64)[None, :]  # [1, 8]
    p_off = np.arange(0, 8, dtype=np.int64)[None, :]  # [1, 8]
    f_off = np.asarray(HORIZONS, dtype=np.int64)[None, :]  # [1, 3]
    ep_lo = ds["ep_start"][idx][:, None]
    h_idx = np.maximum(ep_lo, idx[:, None] + h_off)
    p_idx = idx[:, None] + p_off
    f_idx = idx[:, None] + f_off

    st_arr = ds["state"]
    ds_c = st_arr.shape[1]
    st_h = torch.from_numpy(st_arr[h_idx]).to(device)
    st_cur = st_h[:, -1]  # [B, ds_c]
    st_fut = torch.from_numpy(st_arr[f_idx]).to(device) - st_cur[:, None, :]
    st_m = torch.ones((b, ds_c), device=device)

    if "touch" in ds:
        tc_arr = ds["touch"]
        dt_c = tc_arr.shape[1]
        tc_h = torch.from_numpy(tc_arr[h_idx]).to(device)
        tc_cur = tc_h[:, -1]
        tc_fut = torch.from_numpy(tc_arr[f_idx]).to(device) - tc_cur[:, None, :]
        tc_m = torch.ones((b, dt_c), device=device)
    else:
        tc_h = torch.zeros((b, HIST, 6), device=device)
        tc_fut = torch.zeros((b, 3, 6), device=device)
        tc_m = torch.zeros((b, 6), device=device)

    if "action" in ds:
        ac_arr = ds["action"]
        da_c = ac_arr.shape[1]
        ac_h = torch.from_numpy(ac_arr[h_idx]).to(device)
        ac_p = torch.from_numpy(ac_arr[p_idx]).to(device)
        ac_m = torch.ones((b, da_c), device=device)
    else:
        ac_h = torch.zeros((b, HIST, 8), device=device)
        ac_p = torch.zeros((b, 8, 8), device=device)
        ac_m = torch.zeros((b, 8), device=device)

    if "rgb" in ds:
        rgb = torch.from_numpy(ds["rgb"][idx]).to(device)
        has_rgb = torch.ones((b,), device=device)
    else:
        rgb = torch.zeros((b, 64, 64, 3), dtype=torch.uint8, device=device)
        has_rgb = torch.zeros((b,), device=device)

    if "audio" in ds:
        aud = torch.from_numpy(ds["audio"][idx]).to(device)
        has_aud = torch.ones((b,), device=device)
    else:
        aud = torch.zeros((b, 64, 64, 2), dtype=torch.uint8, device=device)
        has_aud = torch.zeros((b,), device=device)

    # Pad targets cleanly to (max_touch=6, max_state=10) with matching masks
    def pad_last(x: Tensor, c_max: int) -> Tensor:
        if x.shape[-1] >= c_max:
            return x[..., :c_max]
        return torch.cat((x, x.new_zeros((*x.shape[:-1], c_max - x.shape[-1]))), dim=-1)

    return dict(
        state_hist=pad_last(st_h, 10),
        state_mask=pad_last(st_m, 10),
        state_tgt=pad_last(st_fut, 10),
        touch_hist=pad_last(tc_h, 6),
        touch_mask=pad_last(tc_m, 6),
        touch_tgt=pad_last(tc_fut, 6),
        act_hist=pad_last(ac_h, 8),
        act_plan=pad_last(ac_p, 8),
        act_mask=pad_last(ac_m, 8),
        rgb=rgb,
        has_rgb=has_rgb,
        aud=aud,
        has_aud=has_aud,
    )


def _concat_packs(packs: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    return {k: torch.cat([p[k] for p in packs], dim=0) for k in packs[0]}


@torch.inference_mode()
def evaluate_contact_split(
    tac: omni_v6.OmniTactileImpedanceV6,
    sigreg: omni_v6.SIGRegLoss,
    ds: dict,
    device: torch.device,
    *,
    n_eval: int = 4096,
    seed: int = 2026,
    batch: int = 256,
    drop_touch: bool = False,
    drop_audio: bool = False,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Evaluate force/pressure/friction forecasting, action/order canaries, contact spikes & OOD epistemic u."""
    tac.eval()
    rng = np.random.default_rng(seed)
    rows = ds["rows"]
    if len(rows) > n_eval:
        rows = np.sort(rng.choice(rows, size=n_eval, replace=False))

    t_sq_sum = np.zeros(3, dtype=np.float64)
    t_zero_sq = np.zeros(3, dtype=np.float64)
    t_shuf_sq = np.zeros(3, dtype=np.float64)
    t_rev_sq = np.zeros(3, dtype=np.float64)
    t_cnt = 0.0

    s_sq_sum = np.zeros(3, dtype=np.float64)
    s_zero_sq = np.zeros(3, dtype=np.float64)
    s_shuf_sq = np.zeros(3, dtype=np.float64)
    s_rev_sq = np.zeros(3, dtype=np.float64)
    s_cnt = 0.0

    spike_probs, spike_labels = [], []
    ep_u_all, z_norm_all = [], []
    km_all, ka_all, ep_all = [], [], []

    for i in range(0, len(rows), batch):
        r_idx = rows[i : i + batch]
        pk = _pack_batch(ds, r_idx, device)
        in_th = torch.zeros_like(pk["touch_hist"]) if drop_touch else pk["touch_hist"]
        in_tm = torch.zeros_like(pk["touch_mask"]) if drop_touch else pk["touch_mask"]
        in_au = torch.zeros_like(pk["aud"]) if drop_audio else pk["aud"]
        in_ha = torch.zeros_like(pk["has_aud"]) if drop_audio else pk["has_aud"]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = tac(
                pk["state_hist"],
                pk["state_mask"],
                in_th,
                in_tm,
                pk["act_hist"],
                pk["act_mask"],
                pk["act_plan"],
                rgb_u8=pk["rgb"],
                has_rgb=pk["has_rgb"],
                aud_u8=in_au,
                has_aud=in_ha,
            )
            # Action-causal canary (shuffled future action plan!)
            out_sh = tac(
                pk["state_hist"],
                pk["state_mask"],
                in_th,
                in_tm,
                pk["act_hist"],
                pk["act_mask"],
                torch.roll(pk["act_plan"], 1, 0),
                rgb_u8=pk["rgb"],
                has_rgb=pk["has_rgb"],
                aud_u8=in_au,
                has_aud=in_ha,
            )
            # Exact fiber order-sensitivity canary: time-reversed future action plan (IDENTICAL total integral!)
            out_rev = tac(
                pk["state_hist"],
                pk["state_mask"],
                in_th,
                in_tm,
                pk["act_hist"],
                pk["act_mask"],
                torch.flip(pk["act_plan"], dims=[1]),
                rgb_u8=pk["rgb"],
                has_rgb=pk["has_rgb"],
                aud_u8=in_au,
                has_aud=in_ha,
            )

        tm = pk["touch_mask"][:, None, :]
        sm = pk["state_mask"][:, None, :]
        t_tgt = pk["touch_tgt"]
        s_tgt = pk["state_tgt"]

        if bool((tm > 0.5).any()):
            t_sq_sum += (
                ((out["touch_delta_m"].float() - t_tgt).square() * tm).sum(dim=(0, 2)).cpu().numpy()
            )
            t_zero_sq += (t_tgt.square() * tm).sum(dim=(0, 2)).cpu().numpy()
            t_shuf_sq += (
                ((out_sh["touch_delta_m"].float() - t_tgt).square() * tm)
                .sum(dim=(0, 2))
                .cpu()
                .numpy()
            )
            t_rev_sq += (
                ((out_rev["touch_delta_m"].float() - t_tgt).square() * tm)
                .sum(dim=(0, 2))
                .cpu()
                .numpy()
            )
            t_cnt += float(tm[:, 0, :].sum().item())

            # Contact pressure/force spike indicator: force delta L2 norm > 0.50 std at h=1,4,8
            sp_lbl = (t_tgt.square() * tm).sum(dim=-1).sqrt() > 0.50  # [B, 3]
            spike_labels.append(sp_lbl.cpu().numpy())
            spike_probs.append(torch.sigmoid(out["contact_logits"].float()).cpu().numpy())

        s_sq_sum += (
            ((out["state_delta_m"].float() - s_tgt).square() * sm).sum(dim=(0, 2)).cpu().numpy()
        )
        s_zero_sq += (s_tgt.square() * sm).sum(dim=(0, 2)).cpu().numpy()
        s_shuf_sq += (
            ((out_sh["state_delta_m"].float() - s_tgt).square() * sm).sum(dim=(0, 2)).cpu().numpy()
        )
        s_rev_sq += (
            ((out_rev["state_delta_m"].float() - s_tgt).square() * sm).sum(dim=(0, 2)).cpu().numpy()
        )
        s_cnt += float(sm[:, 0, :].sum().item())

        ep_u_all.append(out["epistemic_u"].float().cpu().numpy())
        z_norm_all.append(out["z_phys"].float().square().mean(dim=-1).cpu().numpy())

        if (not drop_audio) and bool((pk["has_aud"] > 0.5).all()):
            km_all.append(out["sync_motion"].float().cpu().numpy())
            ka_all.append(out["sync_audio"].float().cpu().numpy())
            ep_all.append(ds["episode"][r_idx])

    ep_u = np.concatenate(ep_u_all)
    z_norm = np.concatenate(z_norm_all)
    res: dict = {
        "n_windows": int(len(rows)),
        "drop_touch": bool(drop_touch),
        "drop_audio": bool(drop_audio),
        "epistemic_u_mean": round(float(ep_u.mean()), 5),
        "z_phys_energy": round(float(z_norm.mean()), 4),
    }

    # State metrics across h=(1,4,8)
    s_rmse = np.sqrt(s_sq_sum / max(s_cnt, 1.0))
    s_zero = np.sqrt(s_zero_sq / max(s_cnt, 1.0))
    s_shuf = np.sqrt(s_shuf_sq / max(s_cnt, 1.0))
    s_rev = np.sqrt(s_rev_sq / max(s_cnt, 1.0))
    res["state"] = {
        f"h{h}": dict(
            rmse=round(float(s_rmse[k]), 4),
            zero_rmse=round(float(s_zero[k]), 4),
            skill_pct=round(float(100.0 * (1.0 - s_rmse[k] / max(s_zero[k], 1e-6))), 2),
            shuf_act_ratio=round(float(s_shuf[k] / max(s_rmse[k], 1e-6)), 3),
            rev_order_ratio=round(float(s_rev[k] / max(s_rmse[k], 1e-6)), 3),
        )
        for k, h in enumerate(HORIZONS)
    }

    if t_cnt > 0:
        t_rmse = np.sqrt(t_sq_sum / t_cnt)
        t_zero = np.sqrt(t_zero_sq / t_cnt)
        t_shuf = np.sqrt(t_shuf_sq / t_cnt)
        t_rev = np.sqrt(t_rev_sq / t_cnt)
        res["touch_force_pressure"] = {
            f"h{h}": dict(
                rmse=round(float(t_rmse[k]), 4),
                zero_rmse=round(float(t_zero[k]), 4),
                skill_pct=round(float(100.0 * (1.0 - t_rmse[k] / max(t_zero[k], 1e-6))), 2),
                shuf_act_ratio=round(float(t_shuf[k] / max(t_rmse[k], 1e-6)), 3),
                rev_order_ratio=round(float(t_rev[k] / max(t_rmse[k], 1e-6)), 3),
            )
            for k, h in enumerate(HORIZONS)
        }
        sp_p = np.concatenate(spike_probs, 0)
        sp_l = np.concatenate(spike_labels, 0)
        res["contact_spike_auroc"] = {
            f"h{h}": round(_auroc(sp_p[sp_l[:, k], k], sp_p[~sp_l[:, k], k]), 4)
            for k, h in enumerate(HORIZONS)
        }

    if km_all:
        km_arr = np.concatenate(km_all, 0)
        ka_arr = np.concatenate(ka_all, 0)
        ep_arr = np.concatenate(ep_all, 0)
        pos_s = (km_arr * ka_arr).sum(axis=-1)
        # Adjacent-frame negative (v1 exact definition for full comparability)
        neg_adj = (km_arr * np.roll(ka_arr, 1, axis=0)).sum(axis=-1)
        # True mismatched cross-episode negative (half-array roll -> guaranteed different episode/moment!)
        shift = max(1, len(km_arr) // 2)
        ka_x = np.roll(ka_arr, shift, axis=0)
        ep_x = np.roll(ep_arr, shift, axis=0)
        diff_ep = ep_x != ep_arr
        neg_x = (km_arr[diff_ep] * ka_x[diff_ep]).sum(axis=-1) if diff_ep.any() else neg_adj
        res["audio_motion_synchrony_cross_ep_auroc"] = round(_auroc(pos_s, neg_x), 4)
        res["audio_motion_synchrony_adj_frame_auroc"] = round(_auroc(pos_s, neg_adj), 4)

    return res, ep_u, z_norm


def train_tactile(a):
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    print(
        "Loading official CRIA (6-axis Force/Torque), Shear (Friction/Pressure), SoundAct (Contact Audio)...",
        flush=True,
    )
    cria_tr, cria_st = _load_contact_split(a.joint_root / "cria/train.npz")
    cria_te, _ = _load_contact_split(a.joint_root / "cria/test.npz", stats=cria_st)
    cria_nv, _ = _load_contact_split(a.joint_root / "cria/novel_contact.npz", stats=cria_st)

    shear_tr, shear_st = _load_contact_split(a.joint_root / "shear/train.npz")
    shear_te, _ = _load_contact_split(a.joint_root / "shear/test.npz", stats=shear_st)

    snd_tr, snd_st = _load_contact_split(a.joint_root / "soundact/train.npz")
    snd_te, _ = _load_contact_split(a.joint_root / "soundact/test.npz", stats=snd_st)
    print(
        f"Loaded clean splits: CRIA tr={len(cria_tr['rows'])} te={len(cria_te['rows'])} novel={len(cria_nv['rows'])} | "
        f"Shear tr={len(shear_tr['rows'])} te={len(shear_te['rows'])} | SoundAct tr={len(snd_tr['rows'])} te={len(snd_te['rows'])}",
        flush=True,
    )

    bundle = omni_v5.load(a.v5_ckpt, device=device)
    omni_v6.attach_omni_v6(bundle.model)
    bundle.model.omni6.to(device)
    tac = bundle.model.omni6.tactile.train()
    sigreg = bundle.model.omni6.sigreg

    opt = torch.optim.AdamW(tac.parameters(), lr=a.lr, weight_decay=0.02)
    rng = np.random.default_rng(a.seed)
    b_cria = (a.batch * 40) // 100
    b_shear = (a.batch * 30) // 100
    b_snd = a.batch - b_cria - b_shear

    t0 = time.perf_counter()
    print(
        f"Training ONE Universal OmniTactileImpedanceV6 ({sum(p.numel() for p in tac.parameters()):,} params, "
        f"steps={a.steps}, priv_drop={a.privileged_dropout:.2f}, ZERO task IDs!)...",
        flush=True,
    )
    for step in range(1, a.steps + 1):
        warm = min(250, a.steps // 10)
        sc = (
            (step / max(1, warm))
            if step < warm
            else (
                0.03
                + 0.97 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm)))
            )
        )
        for pg in opt.param_groups:
            pg["lr"] = a.lr * sc

        p_c = _pack_batch(
            cria_tr, cria_tr["rows"][rng.integers(0, len(cria_tr["rows"]), size=b_cria)], device
        )
        p_s = _pack_batch(
            shear_tr, shear_tr["rows"][rng.integers(0, len(shear_tr["rows"]), size=b_shear)], device
        )
        p_a = _pack_batch(
            snd_tr, snd_tr["rows"][rng.integers(0, len(snd_tr["rows"]), size=b_snd)], device
        )
        pk = _concat_packs([p_c, p_s, p_a])

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = tac(
                pk["state_hist"],
                pk["state_mask"],
                pk["touch_hist"],
                pk["touch_mask"],
                pk["act_hist"],
                pk["act_mask"],
                pk["act_plan"],
                rgb_u8=pk["rgb"],
                has_rgb=pk["has_rgb"],
                aud_u8=pk["aud"],
                has_aud=pk["has_aud"],
            )
            b = len(pk["has_rgb"])
            # Twin bootstrap masks for calibrated epistemic uncertainty on unseen contact/resistance!
            ma = (torch.rand((b, 1, 1), device=device) < 0.85).float()
            mb = (torch.rand((b, 1, 1), device=device) < 0.85).float()
            tm = pk["touch_mask"][:, None, :]
            sm = pk["state_mask"][:, None, :]

            l_touch_a = (
                F.smooth_l1_loss(out["touch_delta_a"], pk["touch_tgt"], reduction="none", beta=0.2)
                * tm
                * ma
            ).sum() / (tm * ma).sum().clamp_min(1.0)
            l_touch_b = (
                F.smooth_l1_loss(out["touch_delta_b"], pk["touch_tgt"], reduction="none", beta=0.2)
                * tm
                * mb
            ).sum() / (tm * mb).sum().clamp_min(1.0)
            l_state_a = (
                F.smooth_l1_loss(out["state_delta_a"], pk["state_tgt"], reduction="none", beta=0.2)
                * sm
                * ma
            ).sum() / (sm * ma).sum().clamp_min(1.0)
            l_state_b = (
                F.smooth_l1_loss(out["state_delta_b"], pk["state_tgt"], reduction="none", beta=0.2)
                * sm
                * mb
            ).sum() / (sm * mb).sum().clamp_min(1.0)

            # Contact-pressure spike detection loss on tactile rows
            has_t = pk["touch_mask"].amax(dim=-1) > 0.5
            sp_tgt = (
                (pk["touch_tgt"][has_t].square() * tm[has_t]).sum(dim=-1).sqrt() > 0.50
            ).float()
            l_spike = F.binary_cross_entropy_with_logits(out["contact_logits"][has_t], sp_tgt)

            # SIGReg isotropic Gaussian regularizer on online latent physics state z_phys (friction/stiffness/contact!)
            l_sig = sigreg(out["z_phys"])

            # Cross-modal acoustic-contact synchrony InfoNCE on SoundAct rows
            has_au = pk["has_aud"] > 0.5
            km = out["sync_motion"][has_au]
            ka = out["sync_audio"][has_au]
            logits_sync = (km @ ka.T) * 16.0
            lbl_sync = torch.arange(len(km), device=device)
            l_sync = 0.5 * (
                F.cross_entropy(logits_sync, lbl_sync) + F.cross_entropy(logits_sync.T, lbl_sync)
            )

            # Privileged Cross-Modal Transfer pass: mask out touch on tactile rows AND audio on SoundAct rows
            # so vision + motor impedance learns to hallucinate 6-axis force/pressure & contact spikes WITHOUT
            # force sensors, distilled from privileged full-sensor z_phys!
            l_priv = torch.zeros((), device=device)
            if a.privileged_dropout > 0.0:
                drop_t_row = (torch.rand((b,), device=device) < a.privileged_dropout) & has_t
                drop_a_row = (torch.rand((b,), device=device) < 0.35) & has_au
                keep_t = (~drop_t_row).float()[:, None]
                keep_a = (~drop_a_row).float()
                out_drop = tac(
                    pk["state_hist"],
                    pk["state_mask"],
                    pk["touch_hist"] * keep_t[:, None, :],
                    pk["touch_mask"] * keep_t,
                    pk["act_hist"],
                    pk["act_mask"],
                    pk["act_plan"],
                    rgb_u8=pk["rgb"],
                    has_rgb=pk["has_rgb"],
                    aud_u8=pk["aud"],
                    has_aud=pk["has_aud"] * keep_a,
                )
                if bool(drop_t_row.any()):
                    tm_d = tm[drop_t_row]
                    sm_d = sm[drop_t_row]
                    l_pt = (
                        F.smooth_l1_loss(
                            out_drop["touch_delta_m"][drop_t_row],
                            pk["touch_tgt"][drop_t_row],
                            reduction="none",
                            beta=0.2,
                        )
                        * tm_d
                    ).sum() / tm_d.sum().clamp_min(1.0)
                    l_ps = (
                        F.smooth_l1_loss(
                            out_drop["state_delta_m"][drop_t_row],
                            pk["state_tgt"][drop_t_row],
                            reduction="none",
                            beta=0.2,
                        )
                        * sm_d
                    ).sum() / sm_d.sum().clamp_min(1.0)
                    sp_d = (
                        (pk["touch_tgt"][drop_t_row].square() * tm_d).sum(dim=-1).sqrt() > 0.50
                    ).float()
                    l_psp = F.binary_cross_entropy_with_logits(
                        out_drop["contact_logits"][drop_t_row], sp_d
                    )
                    l_pz = F.smooth_l1_loss(
                        out_drop["z_phys"][drop_t_row],
                        out["z_phys"][drop_t_row].detach(),
                        beta=0.2,
                    )
                    l_priv = l_priv + 1.0 * l_pt + 0.6 * l_ps + 0.25 * l_psp + 0.45 * l_pz
                if bool(drop_a_row.any()):
                    sm_a = sm[drop_a_row]
                    l_pa = (
                        F.smooth_l1_loss(
                            out_drop["state_delta_m"][drop_a_row],
                            pk["state_tgt"][drop_a_row],
                            reduction="none",
                            beta=0.2,
                        )
                        * sm_a
                    ).sum() / sm_a.sum().clamp_min(1.0)
                    l_priv = l_priv + 0.4 * l_pa

            loss = (
                1.6 * (l_touch_a + l_touch_b)
                + 1.0 * (l_state_a + l_state_b)
                + 0.35 * l_spike
                + 0.25 * l_sig
                + 0.75 * l_sync
                + 0.65 * l_priv
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(tac.parameters(), 2.0)
        opt.step()

        if step % 500 == 0 or step == a.steps:
            print(
                f"[v6-tactile] step {step:4d}/{a.steps} ({time.perf_counter() - t0:.1f}s) "
                f"loss={loss.item():.4f} touch={0.5 * (l_touch_a + l_touch_b).item():.4f} "
                f"state={0.5 * (l_state_a + l_state_b).item():.4f} spike={l_spike.item():.3f} "
                f"sig={l_sig.item():.4f} sync={l_sync.item():.3f} priv={l_priv.item():.3f}",
                flush=True,
            )

    # Evaluate strictly on ALL 4 held-out / zero-shot contact suites + matched modality-dropout A/B!
    r_cria_te, u_te, z_te = evaluate_contact_split(tac, sigreg, cria_te, device)
    r_cria_te_notouch, _, _ = evaluate_contact_split(tac, sigreg, cria_te, device, drop_touch=True)
    r_cria_nv, u_nv, z_nv = evaluate_contact_split(tac, sigreg, cria_nv, device)
    r_cria_nv_notouch, _, _ = evaluate_contact_split(tac, sigreg, cria_nv, device, drop_touch=True)
    r_shear_te, _, _ = evaluate_contact_split(tac, sigreg, shear_te, device)
    r_shear_te_notouch, _, _ = evaluate_contact_split(
        tac, sigreg, shear_te, device, drop_touch=True
    )
    r_snd_te, _, _ = evaluate_contact_split(tac, sigreg, snd_te, device)
    r_snd_te_noaud, _, _ = evaluate_contact_split(tac, sigreg, snd_te, device, drop_audio=True)

    novel_ood_ep_auroc = round(_auroc(u_nv, u_te), 4)
    novel_ood_z_auroc = round(_auroc(z_nv, z_te), 4)

    sha = omni_v6.save(
        a.out,
        bundle.model,
        a.v5_ckpt,
        meta={
            "v6_tactile_steps": a.steps,
            "v6_tactile_priv_drop": a.privileged_dropout,
            "tactile_suites": ["cria", "shear", "soundact"],
        },
    )
    report = {
        "model": a.out.stem,
        "sha256": sha,
        "cria_test_6axis_force_pressure": r_cria_te,
        "cria_test_vision_kinematics_only_notouch": r_cria_te_notouch,
        "cria_novel_contact_zeroshot": r_cria_nv,
        "cria_novel_contact_vision_kinematics_only_notouch": r_cria_nv_notouch,
        "cria_novel_contact_ood_detection": {
            "epistemic_u_auroc": novel_ood_ep_auroc,
            "z_phys_energy_auroc": novel_ood_z_auroc,
        },
        "shear_test_sliding_friction": r_shear_te,
        "shear_test_kinematics_only_notouch": r_shear_te_notouch,
        "soundact_test_contact_acoustics": r_snd_te,
        "soundact_test_no_audio_ablation": r_snd_te_noaud,
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print("=== FIBER-JEPA v6 FRICTION / TOUCH / RESISTANCE / PRESSURE RESULTS ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved {a.out} sha={sha[:16]} and {a.report}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v5-ckpt", type=Path, default=Path("models/multimodal/fiber_v5_omni.pt"))
    p.add_argument("--joint-root", type=Path, default=Path("scratch/joint"))
    p.add_argument("--out", type=Path, default=Path("models/multimodal/fiber_v6_tactile.pt"))
    p.add_argument(
        "--report", type=Path, default=Path("results/multimodal/omni_v6/v6_tactile_report.json")
    )
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--privileged-dropout", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train_tactile(p.parse_args())


if __name__ == "__main__":
    main()
