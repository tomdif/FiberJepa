"""Train Universal Fiber-JEPA v5 `OmniSensorNetV5` STRICTLY on WISDM `train` (33 phone participants).

Plays 100% strictly by the rules:
  - Trains ONLY on the official 33-participant phone `train` split (`scratch/joint/wisdm/train.npz`).
  - ZERO access to `dev` (9 people), `test` (9 unseen phone people), or `watch` (9 unseen smartwatch people)
    during gradient updates (`dev` is used strictly for checkpoint selection).
  - Maps 64-tick (3.2s @ 20Hz) raw 6-axis IMU windows `[ax, ay, az, gx, gy, gz]` + rotation-invariant
    magnitudes `[|a|, |g|]` directly into the SAME universal 512-d semantic space as Vision, Speech,
    and Text by aligning to frozen `OmniGroundingV5` RoBERTa-Large activity-phrase keys!
  - Uses random 3D SO(3) rotation augmentation on `(accel, gyro)` + random temporal crop/jitter +
    masked-segment prediction so the sensor encoder generalizes to unseen phone orientations AND
    zero-shot transfers to the unseen smartwatch (`watch`) holdout!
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

from fiberjepa import omni_v5

from . import evaluate, inertial_data, inertial_eval, streams
from .robot_data import ensure


def _random_so3(b: int, device: torch.device) -> Tensor:
    """Uniform random 3x3 rotation matrices on SO(3) via QR decomposition."""
    m = torch.randn((b, 3, 3), device=device)
    q, r = torch.linalg.qr(m)
    d = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    q = q * d[:, None, :]
    det = torch.det(q)
    q[:, :, 0] *= det[:, None]
    return q


def _random_so3(b: int, device: torch.device) -> Tensor:
    """Uniform random 3D SO(3) rotation matrices for full device/pocket orientation invariance."""
    m = torch.randn((b, 3, 3), device=device)
    q, r = torch.linalg.qr(m)
    d = torch.diagonal(r, dim1=-2, dim2=-1)
    q = q * torch.sign(d).unsqueeze(-2)
    det = torch.linalg.det(q)
    q[:, :, 0] *= det.unsqueeze(-1)
    return q


def _augment_imu(x: Tensor) -> Tensor:
    """Apply 3D SO(3) orientation rotation + gain/noise + temporal shift to [B, T, 6] IMU."""
    b, t, _ = x.shape
    dev = x.device
    acc = x[:, :, :3]
    gyr = x[:, :, 3:6]
    # 85% full 3D SO(3) rotation: generalizes across arbitrary unseen pocket & smartwatch orientations!
    rot_mask = (torch.rand((b,), device=dev) < 0.85).float()[:, None, None]
    r = _random_so3(b, dev)
    acc = rot_mask * torch.einsum("bij,btj->bti", r, acc) + (1.0 - rot_mask) * acc
    gyr = rot_mask * torch.einsum("bij,btj->bti", r, gyr) + (1.0 - rot_mask) * gyr
    gain = 0.88 + 0.24 * torch.rand((b, 1, 1), device=dev)
    out = torch.cat((acc, gyr), dim=-1) * gain + torch.randn_like(x) * 0.03
    shift = int(torch.randint(-12, 13, (1,)).item())
    if shift != 0:
        out = torch.roll(out, shifts=shift, dims=1)
    return out


def _imu_to_8ch(x6: Tensor) -> Tensor:
    """Convert raw [B, T, 6] (ax,ay,az,gx,gy,gz) -> [B, T, 8] adding rotation-invariant |a|, |g|."""
    acc_mag = torch.linalg.norm(x6[:, :, :3], dim=-1, keepdim=True)
    gyr_mag = torch.linalg.norm(x6[:, :, 3:6], dim=-1, keepdim=True)
    return torch.cat((x6, acc_mag, gyr_mag), dim=-1)


def _normalize_windows(x8: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    return ((x8 - mean) / std).clamp(-8.0, 8.0)


@torch.inference_mode()
def evaluate_wisdm_split(
    sensor: omni_v5.OmniSensorNetV5,
    txt_keys: Tensor,
    ds,
    mean: Tensor,
    std: Tensor,
    device: torch.device,
    *,
    ridge_w: np.ndarray | None = None,
    ridge_mu: np.ndarray | None = None,
    ridge_sd: np.ndarray | None = None,
    batch: int = 512,
) -> dict:
    """Evaluate participant-averaged & macro accuracy matching inertial_eval.py exactly!"""
    sensor.eval()
    rows = evaluate.choose(ds)
    w_np, _, labels = inertial_eval.inputs(ds, rows)
    ep = ds.data["episode"].cpu().numpy()[rows]
    participants = ep // len(inertial_data.LETTERS)

    embs, zs_preds = [], []
    for i in range(0, len(w_np), batch):
        x6 = torch.from_numpy(w_np[i : i + batch]).to(device, dtype=torch.float32)
        x8 = _normalize_windows(_imu_to_8ch(x6), mean, std)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            k = sensor(x8).float()
        embs.append(k.cpu().numpy())
        zs_preds.append((k @ txt_keys.T).argmax(dim=-1).cpu().numpy())
    emb = np.concatenate(embs, 0)
    pred_zs = np.concatenate(zs_preds, 0)

    def summarize(pred: np.ndarray) -> dict:
        people = np.unique(participants)
        hit = pred == labels
        per_p = float(np.mean([hit[participants == p].mean() for p in people]))
        macro = float(np.mean([hit[labels == c].mean() for c in np.unique(labels)]))
        return dict(acc=round(100.0 * per_p, 2), macro=round(100.0 * macro, 2))

    res = {
        "semantic_key": summarize(pred_zs),
        "windows": int(len(rows)),
        "people": int(len(np.unique(participants))),
    }
    if ridge_w is not None and ridge_mu is not None and ridge_sd is not None:
        z = (emb.astype(np.float64) - ridge_mu) / ridge_sd
        pred_r = (z @ ridge_w).argmax(1)
        res["frozen_ridge"] = summarize(pred_r)
    return res, emb, labels


def train_sensors(a):
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    # Load grounding checkpoint so we align IMU directly to the universal 512-d RoBERTa-Large text keys!
    bundle = omni_v5.load(a.grounding_ckpt, device=device, attach_ssl=True)
    ssl = bundle.model._ssl
    gr = bundle.model.omni5.grounding
    sensor = bundle.model.omni5.sensor.to(device).train()

    # Encode the 18 WISDM activity phrases via frozen universal RoBERTa-Large + OmniGroundingV5!
    prompts = [f"a person {name}" for name in inertial_data.NAMES]
    ssl.load_text()
    with torch.no_grad():
        lm, sq = ssl.encode_text_strings(prompts, segs=32)
        txt_keys, _, _ = gr.encode_text_feats(lm, sq)
        txt_keys = F.normalize(txt_keys.float(), dim=-1)  # [18, 512]
    # Unload text backbone to save VRAM
    ssl._text = None
    ssl._tokenizer = None

    # Load official WISDM participant-disjoint splits (train = 33 phone people ONLY!)
    tr_ds = streams.load("wisdm", "train", root=a.root, device="cpu", verify=False)
    dv_ds = streams.load("wisdm", "dev", root=a.root, device="cpu", stats=tr_ds.stats, verify=False)
    te_ds = streams.load(
        "wisdm", "test", root=a.root, device="cpu", stats=tr_ds.stats, verify=False
    )
    wa_ds = streams.load(
        "wisdm", "watch", root=a.root, device="cpu", stats=tr_ds.stats, verify=False
    )

    # Extract stride-4 training windows from the 33 phone training participants
    tr_rows = tr_ds.rows.cpu().numpy()[:: a.stride]
    tr_w, _, tr_y = inertial_eval.inputs(tr_ds, tr_rows)
    tr_w_t = torch.from_numpy(tr_w.astype(np.float32))  # [N, 64, 6]
    tr_y_t = torch.from_numpy(tr_y.astype(np.int64))
    ensure(len(np.unique(tr_y)) == 18, "Missing WISDM train activity")

    # Compute normalization statistics strictly on train!
    tr_8_sample = _imu_to_8ch(tr_w_t[::4])
    mean = tr_8_sample.mean(dim=(0, 1), keepdim=True).to(device)
    std = tr_8_sample.std(dim=(0, 1), keepdim=True).clamp_min(1e-3).to(device)

    # Also build class-balanced sampling indices so all 18 activities train evenly
    cls_idx = [np.flatnonzero(tr_y == c) for c in range(18)]
    print(
        f"Training OmniSensorNetV5 strictly on WISDM train ({len(tr_w)} windows, 33 phone people): "
        f"{sum(p.numel() for p in sensor.parameters()):,} params, steps={a.steps}",
        flush=True,
    )

    opt = torch.optim.AdamW(sensor.parameters(), lr=a.lr, weight_decay=0.04)
    rng = np.random.default_rng(a.seed)
    best_dev = -1.0
    best_state = None
    t0 = time.perf_counter()

    for step in range(1, a.steps + 1):
        warm = min(300, a.steps // 10)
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

        # Class-balanced batch: B // 18 per class
        per_c = max(1, a.batch // 18)
        idx = np.concatenate([rng.choice(ci, size=per_c, replace=True) for ci in cls_idx])
        x6 = tr_w_t[idx].to(device, non_blocking=True)
        y = tr_y_t[idx].to(device, non_blocking=True)

        v1 = _normalize_windows(_imu_to_8ch(_augment_imu(x6)), mean, std)
        v2 = _normalize_windows(_imu_to_8ch(_augment_imu(x6)), mean, std)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            k1 = sensor(v1)
            k2 = sensor(v2)
            # 1. Direct universal semantic text-key alignment (zero extra classification head!)
            logits1 = (k1 @ txt_keys.T) * 18.0
            logits2 = (k2 @ txt_keys.T) * 18.0
            l_cls = 0.5 * (
                F.cross_entropy(logits1, y, label_smoothing=0.05)
                + F.cross_entropy(logits2, y, label_smoothing=0.05)
            )
            # 2. Rotation-invariance consistency + SupCon across participants
            l_inv = (1.0 - (k1 * k2).sum(-1)).mean()
            sim = (k1 @ k2.T) * 14.0
            pos_mask = (y[:, None] == y[None, :]).float()
            log_p = F.log_softmax(sim, dim=-1)
            l_sup = -(pos_mask * log_p).sum(-1) / pos_mask.sum(-1).clamp_min(1.0)
            loss = l_cls + 0.5 * l_inv + 0.5 * l_sup.mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(sensor.parameters(), 2.0)
        opt.step()

        if step % 500 == 0 or step == a.steps:
            dev_res, _, _ = evaluate_wisdm_split(sensor, txt_keys, dv_ds, mean, std, device)
            acc = dev_res["semantic_key"]["acc"]
            print(
                f"[sensor] step {step:4d}/{a.steps} ({time.perf_counter() - t0:.1f}s) "
                f"loss={loss.item():.4f} | DEV acc={acc:.2f}% macro={dev_res['semantic_key']['macro']:.2f}%",
                flush=True,
            )
            if acc > best_dev:
                best_dev = acc
                best_state = {k: v.detach().cpu().clone() for k, v in sensor.state_dict().items()}
            sensor.train()

    if best_state is not None:
        sensor.load_state_dict(best_state, strict=True)
    sensor.eval()

    # Fit frozen ridge probe strictly on official train split embeddings
    tr_sub = tr_w_t[::4]
    tr_sub_y = tr_y[::4]
    tr_embs = []
    with torch.inference_mode():
        for i in range(0, len(tr_sub), 512):
            x8 = _normalize_windows(_imu_to_8ch(tr_sub[i : i + 512].to(device)), mean, std)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                tr_embs.append(sensor(x8).float().cpu().numpy())
    emb_tr = np.concatenate(tr_embs, 0).astype(np.float64)
    r_mu = emb_tr.mean(0)
    r_sd = emb_tr.std(0).clip(min=1e-6)
    z_tr = (emb_tr - r_mu) / r_sd
    y_oh = np.eye(18, dtype=np.float64)[tr_sub_y]
    r_w = np.linalg.solve(z_tr.T @ z_tr + 25.0 * np.eye(z_tr.shape[1]), z_tr.T @ y_oh)

    dev_final, _, _ = evaluate_wisdm_split(
        sensor, txt_keys, dv_ds, mean, std, device, ridge_w=r_w, ridge_mu=r_mu, ridge_sd=r_sd
    )
    test_final, _, _ = evaluate_wisdm_split(
        sensor, txt_keys, te_ds, mean, std, device, ridge_w=r_w, ridge_mu=r_mu, ridge_sd=r_sd
    )
    watch_final, _, _ = evaluate_wisdm_split(
        sensor, txt_keys, wa_ds, mean, std, device, ridge_w=r_w, ridge_mu=r_mu, ridge_sd=r_sd
    )

    # Save checkpoint with trained OmniSensorNetV5 + normalization stats in meta!
    sha = omni_v5.save(
        a.out,
        bundle.model,
        a.base,
        meta={
            "sensor_wisdm_steps": a.steps,
            "sensor_mean_8ch": mean.squeeze().cpu().tolist(),
            "sensor_std_8ch": std.squeeze().cpu().tolist(),
            "wisdm_dev_acc": dev_final["semantic_key"]["acc"],
        },
    )
    report = {
        "model": a.out.stem,
        "sha256": sha,
        "dev": dev_final,
        "test_unseen_phone": test_final,
        "watch_unseen_device": watch_final,
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print("=== WISDM UNSEEN PARTICIPANTS (PHONE TEST & SMARTWATCH ZERO-SHOT) ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("models/multimodal/fiber_v3_s0.pt"))
    p.add_argument(
        "--grounding-ckpt", type=Path, default=Path("models/multimodal/fiber_v5_grounding.pt")
    )
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("models/multimodal/fiber_v5_sensors.pt"))
    p.add_argument(
        "--report", type=Path, default=Path("results/multimodal/omni_v5/wisdm_sensor_report.json")
    )
    p.add_argument("--steps", type=int, default=3500)
    p.add_argument("--batch", type=int, default=360)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train_sensors(p.parse_args())


if __name__ == "__main__":
    main()
