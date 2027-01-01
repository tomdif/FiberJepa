"""Train & evaluate RequestV2 (shared-weight, factor-masked voice-text aligned) on Tempo."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiberjepa import request, request_v2

from . import tempo_words as words

STEPS = 2000
BATCH = 48
SEEDS = (0, 42, 3072)


def _masks(y: torch.Tensor):
    movement = y != 6
    rate_mask = movement & (y % 2 == 0)  # plain: slow(0), normal(2), fast(4)
    shape_mask = movement & ((y // 2) == 1)  # normal pace: plain(2), smooth(3)
    return rate_mask, shape_mask


def _separate_task_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    rate_mask, shape_mask = _masks(y)

    def masked_ce(z: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        loss = F.cross_entropy(z, target.masked_fill(~mask, -100), reduction="none")
        return loss.sum() / mask.sum().clamp_min(1)

    pace = masked_ce(logits[:, :3], y // 2, rate_mask)
    smooth = masked_ce(logits[:, 3:5], y % 2, shape_mask)
    decline = F.cross_entropy(logits[:, 5:7], (y == 6).long())
    return pace + smooth + 1.15 * decline


def _masked_cosine_align(za: torch.Tensor, zb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Cosine + MSE feature alignment strictly over masked examples (zero spurious correlation!)."""
    if not mask.any():
        return za.new_zeros(())
    a = F.normalize(za[mask], dim=-1)
    b = F.normalize(zb.detach()[mask], dim=-1)
    return (1.0 - (a * b).sum(-1)).mean() + 0.25 * F.mse_loss(za[mask], zb.detach()[mask])


def _masked_kl(
    v_logits: torch.Tensor, t_logits: torch.Tensor, mask: torch.Tensor, temp: float = 1.5
):
    if not mask.any():
        return v_logits.new_zeros(())
    p_t = F.softmax(t_logits.detach()[mask] / temp, dim=-1)
    log_p_v = F.log_softmax(v_logits[mask] / temp, dim=-1)
    return F.kl_div(log_p_v, p_t, reduction="batchmean") * (temp**2)


def _factor_masked_align(
    zv: torch.Tensor,
    zt: torch.Tensor,
    lv: torch.Tensor,
    lt: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """Align voice -> text PER FACTOR using exact Separate masks (never leaks smooth -> normal!)."""
    rate_mask, shape_mask = _masks(y)
    all_mask = torch.ones_like(rate_mask)
    # 1. Per-factor cosine + MSE representation alignment
    feat_loss = (
        _masked_cosine_align(zv[:, 0], zt[:, 0], rate_mask)
        + _masked_cosine_align(zv[:, 1], zt[:, 1], shape_mask)
        + _masked_cosine_align(zv[:, 2], zt[:, 2], all_mask)
    ) / 3.0
    # 2. Per-factor posterior KL distillation (text -> voice)
    kl_loss = (
        _masked_kl(lv[:, :3], lt[:, :3], rate_mask)
        + _masked_kl(lv[:, 3:5], lt[:, 3:5], shape_mask)
        + _masked_kl(lv[:, 5:7], lt[:, 5:7], all_mask)
    ) / 3.0
    # 3. Contrastive phrase alignment strictly on refusal/semantic query z[:, 2]
    a = F.normalize(zv[:, 2], dim=-1)
    b = F.normalize(zt.detach()[:, 2], dim=-1)
    sim = (a @ b.T) / 0.12
    lbl = torch.arange(len(a), device=a.device)
    nce = 0.5 * (F.cross_entropy(sim, lbl) + F.cross_entropy(sim.T, lbl))
    return feat_loss + 0.5 * kl_loss + 0.15 * nce


def _attn_orthogonality(attn: torch.Tensor) -> torch.Tensor:
    a0 = F.normalize(attn[:, 0], dim=-1)
    a1 = F.normalize(attn[:, 1], dim=-1)
    return (a0 * a1).sum(-1).square().mean()


def fit_seed(teach: dict, seed: int, device: torch.device, steps: int = STEPS):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 884211)
    x = teach["keys"].to(device)
    t = teach["tokens"].to(device)
    y = teach["labels"].to(device)
    n_views, n_items = x.shape[:2]

    model = request_v2.RequestV2(width=128, drop=0.14).to(device)
    model.calibrate(x)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.015)

    for step in range(steps):
        idx = torch.randint(n_items, (BATCH,), generator=gen).to(device)
        v1 = torch.randint(1, n_views, (BATCH,), generator=gen).to(device)
        v2 = (v1 + torch.randint(1, n_views - 1, (BATCH,), generator=gen).to(device) - 1) % (
            n_views - 1
        ) + 1
        yi = y[idx]

        xt, tt = x[0, idx], t[0, idx]
        at_flag = torch.zeros(BATCH, dtype=torch.bool, device=device)

        # Inter-voice feature mixup (50%) creates a continuous spectrum of unseen speakers!
        xv1, tv1 = x[v1, idx], t[v1, idx]
        xv2, tv2 = x[v2, idx], t[v2, idx]
        lam = torch.where(
            torch.rand(BATCH, device=device) < 0.5,
            torch.rand(BATCH, device=device) * 0.6 + 0.2,
            torch.ones(BATCH, device=device),
        )
        x_mix = lam[:, None] * xv1 + (1.0 - lam[:, None]) * xv2 + 0.05 * torch.randn_like(xv1)
        t_mix = lam[:, None, None] * tv1.float() + (1.0 - lam[:, None, None]) * tv2.float()
        av_flag = torch.ones(BATCH, dtype=torch.bool, device=device)

        lt, zt, att_t = model.encode(xt, tt, at_flag, token_drop=0.0)
        lv1, zv1, att_v1 = model.encode(x_mix, t_mix, av_flag, token_drop=0.12)
        lv2, zv2, _ = model.encode(xv2, tv2, av_flag, token_drop=0.12)

        loss_task = (
            _separate_task_loss(lt, yi)
            + _separate_task_loss(lv1, yi)
            + 0.5 * _separate_task_loss(lv2, yi)
        )
        loss_align = _factor_masked_align(zv1, zt, lv1, lt, yi) + 0.5 * _factor_masked_align(
            zv1, zv2, lv1, lv2, yi
        )
        loss_orth = 0.06 * (_attn_orthogonality(att_t) + _attn_orthogonality(att_v1))
        loss = loss_task + 0.55 * loss_align + loss_orth

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        lr = 0.00005 + 0.000725 * (1.0 + math.cos(math.pi * step / max(1, steps - 1)))
        opt.param_groups[0]["lr"] = lr
        opt.step()
        if (step + 1) % 500 == 0 or step == 0:
            print(
                f"  seed {seed} step {step + 1}/{steps} loss={float(loss.detach()):.3f}", flush=True
            )

    return model.cpu().eval()


@torch.inference_mode()
def extract(model: request_v2.RequestV2, table: dict, device: torch.device):
    model = model.to(device).eval()
    x, t = table["keys"], table["tokens"]
    all_l, all_z = [], []
    for k in range(len(x)):
        is_a = k != 0
        ls, zs = [], []
        for i in range(0, x.shape[1], 128):
            xb = x[k, i : i + 128].to(device)
            tb = t[k, i : i + 128].to(device)
            ab = torch.full((len(xb),), is_a, dtype=torch.bool, device=device)
            lg, z, _ = model.encode(xb, tb, ab)
            ls.append(lg.cpu())
            zs.append(z.cpu())
        all_l.append(torch.cat(ls))
        all_z.append(torch.cat(zs))
    model.cpu()
    return torch.stack(all_l).numpy(), torch.stack(all_z).numpy()


def calibrate_seed(model: request_v2.RequestV2, teach: dict, check: dict, device: torch.device):
    _, teach_z = extract(model, teach, device)
    y_t = teach["labels"].numpy()
    tf = teach_z.reshape(teach_z.shape[0] * teach_z.shape[1], -1).astype(np.float64)
    tf = tf / np.maximum(np.linalg.norm(tf, axis=-1, keepdims=True), 1e-8)
    y_all = np.tile(y_t, teach_z.shape[0])
    in_bank = tf[y_all != 6]
    ref_bank = tf[y_all == 6]

    check_l, check_z = extract(model, check, device)
    cal = request_v2.CalibratedRefusal(in_bank, ref_bank).fit(
        check_l, check_z, check["labels"].numpy()
    )
    return cal, check_l, check_z


def apply_calibration(cal: request_v2.CalibratedRefusal, logits: np.ndarray, feats: np.ndarray):
    out = np.empty_like(logits, dtype=np.float64)
    for v in range(len(logits)):
        out[v] = cal.adjust_logits(logits[v], feats[v], is_audio=(v != 0))
    return out


def summarize_language(logits_3seed: np.ndarray, labels: np.ndarray, frame):
    chosen = request.edits(logits_3seed, frame)
    move = labels != 6
    hold = np.isin(labels, [1, 5])
    out = {}
    for name, sl in (("speech", slice(1, None)), ("writing", slice(0, 1))):
        a = chosen[:, sl, :]
        good = a == labels
        out[name] = dict(
            all=round(100.0 * float(good.mean()), 2),
            motion=round(100.0 * float(good[..., move].mean()), 2),
            seen_motion=round(100.0 * float(good[..., move & ~hold].mean()), 2),
            missing=round(100.0 * float(good[..., hold].mean()), 2) if hold.any() else None,
            declined=round(100.0 * float(good[..., ~move].mean()), 2),
            false_refusal=round(100.0 * float((a[..., move] == 6).mean()), 2),
        )
    return out


def run(a):
    torch.set_num_threads(a.threads)
    t0 = time.perf_counter()
    device = torch.device(a.device)
    teach = words.read("teach")
    check = words.read("check")
    models_out = Path("models/multimodal/tempo_v2")
    models_out.mkdir(parents=True, exist_ok=True)

    if not a.eval_only:
        for seed in SEEDS:
            m = fit_seed(teach, seed, device, steps=a.steps)
            cal, _, _ = calibrate_seed(m, teach, check, device)
            torch.save(
                dict(
                    seed=seed,
                    weights=m.state_dict(),
                    in_bank=cal.in_bank.astype(np.float32),
                    ref_bank=cal.ref_bank.astype(np.float32),
                    calibration=dict(
                        weights=cal.weights.tolist(),
                        bias_text=cal.bias_text,
                        bias_audio=cal.bias_audio,
                        conformal_q=cal.conformal_q,
                    ),
                ),
                models_out / f"request_v2_s{seed}.pt",
            )
            print(
                f"seed {seed} done ({time.perf_counter() - t0:.1f}s) "
                f"cal_w={np.round(cal.weights, 2).tolist()} "
                f"bt={cal.bias_text:.2f} ba={cal.bias_audio:.2f}",
                flush=True,
            )
        if a.train_only:
            return

    from fiberjepa import tempo

    from . import tempo_forecasts as pred
    from . import tempo_report as trep
    from . import tempo_request as orig_req
    from . import tempo_scoring as score

    paired = words.read("paired")
    frame = orig_req.reference()
    raw_check, cal_check = [], []
    raw_paired, cal_paired = [], []
    for seed in SEEDS:
        ckpt = torch.load(
            models_out / f"request_v2_s{seed}.pt", map_location="cpu", weights_only=False
        )
        m = request_v2.RequestV2(width=128, drop=0.14)
        m.load_state_dict(ckpt["weights"], strict=True)
        cdict = ckpt["calibration"]
        cal = request_v2.CalibratedRefusal(
            ckpt["in_bank"],
            ckpt["ref_bank"],
            weights=cdict["weights"],
            bias_text=cdict["bias_text"],
            bias_audio=cdict["bias_audio"],
            conformal_q=cdict["conformal_q"],
        )
        cl, cz = extract(m, check, device)
        pl, pz = extract(m, paired, device)
        raw_check.append(cl)
        cal_check.append(apply_calibration(cal, cl, cz))
        raw_paired.append(pl)
        cal_paired.append(apply_calibration(cal, pl, pz))

    raw_check = np.stack(raw_check)
    cal_check = np.stack(cal_check)
    raw_paired = np.stack(raw_paired)
    cal_paired = np.stack(cal_paired)

    base_paired = pred.answers("paired")
    y_p = paired["labels"].numpy()
    base_complete = summarize_language(base_paired["complete"], y_p, frame)
    base_separate = summarize_language(base_paired["separate"], y_p, frame)
    v2_raw = summarize_language(raw_paired, y_p, frame)
    v2_cal = summarize_language(cal_paired, y_p, frame)
    v2_chk = summarize_language(cal_check, check["labels"].numpy(), frame)

    turn_m = pred.answers("turn")
    new_m = pred.answers("new")
    turn_end = trep.movements("turn")[0]["endpoint"]
    new_end = trep.movements("new")[0]["endpoint"]
    turn_coords = frame.encode(tempo.moments(turn_m["detail_video_local"]))
    new_coords = frame.encode(tempo.moments(new_m["detail_video_local"]))

    def eval_comp(logits_3seed, coords, end_arr, rule="sum"):
        res = []
        for s_idx in range(3):
            ep = score.episode(frame, logits_3seed[s_idx, 1:], coords[s_idx], end_arr, rule=rule)
            res.append(ep["solved"])
        return np.stack(res).mean(0)

    base_comp_sum = eval_comp(base_paired["complete"], turn_coords, new_end, rule="sum")
    base_sep_fields = eval_comp(base_paired["separate"], turn_coords, new_end, rule="fields")
    v2_comp_sum = eval_comp(cal_paired, turn_coords, new_end, rule="sum")
    v2_comp_fields = eval_comp(cal_paired, turn_coords, new_end, rule="fields")
    v2_comp_rev = eval_comp(cal_paired, new_coords, turn_end, rule="sum")

    def speech_family_acc(logits_3seed, mask_fn):
        chosen = request.edits(logits_3seed, frame)[:, 1:]
        good = (chosen == y_p).astype(float).reshape(3, 4, 24, 4, 7)
        return mask_fn(good).mean((0, 1, 3, 4))

    summary = dict(
        params=sum(p.numel() for p in request_v2.RequestV2().parameters()),
        check_calibrated=v2_chk,
        paired_language=dict(
            baseline_complete=base_complete,
            baseline_separate=base_separate,
            request_v2_raw=v2_raw,
            request_v2_calibrated=v2_cal,
        ),
        paired_gains_speech=dict(
            all_vs_complete=score.interval(
                speech_family_acc(cal_paired, lambda g: g)
                - speech_family_acc(base_paired["complete"], lambda g: g)
            ),
            all_vs_separate=score.interval(
                speech_family_acc(cal_paired, lambda g: g)
                - speech_family_acc(base_paired["separate"], lambda g: g)
            ),
            missing_vs_separate=score.interval(
                speech_family_acc(cal_paired, lambda g: g[..., [1, 5]])
                - speech_family_acc(base_paired["separate"], lambda g: g[..., [1, 5]])
            ),
            refusal_vs_complete=score.interval(
                speech_family_acc(cal_paired, lambda g: g[..., [6]])
                - speech_family_acc(base_paired["complete"], lambda g: g[..., [6]])
            ),
        ),
        composition_turn_to_new=dict(
            baseline_complete_sum=round(100.0 * float(base_comp_sum.mean()), 2),
            baseline_separate_fields=round(100.0 * float(base_sep_fields.mean()), 2),
            request_v2_sum=round(100.0 * float(v2_comp_sum.mean()), 2),
            request_v2_fields=round(100.0 * float(v2_comp_fields.mean()), 2),
            request_v2_new_to_turn_sum=round(100.0 * float(v2_comp_rev.mean()), 2),
            gain_sum_vs_complete=score.interval(v2_comp_sum - base_comp_sum),
            gain_fields_vs_separate=score.interval(v2_comp_fields - base_sep_fields),
        ),
    )
    out = Path("benchmarks/multimodal/scores/tempo/request_v2_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    run(p.parse_args())
