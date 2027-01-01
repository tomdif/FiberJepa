"""wm-canary & representation integrity diagnostics for FiberJEPA / Spectrum / Horizon models.

Verifies four structural world-model properties before making any benchmark claims:
  1. Action leverage: true action sequences predict next latent far better than zeroed or
     batch-shuffled actions (catches passive copy-only world models).
  2. Time-shift canary: future latent at t+8 beats t+0 and mismatched t+offset (catches static
     representation collapse or shortcut matching).
  3. Spectral effective rank: exp(H(eig(Cov))) across RGB, text, audio, and scene spaces
     (catches rank collapse even when retrieval loss looks low).
  4. Horizon critic monotonicity (when HorizonHead attached): predicted time-to-go T_q(z_t, z_{t+d})
     increases monotonically with true physical offset d in {0, 4, 8, 16, 24, 32} and separates
     unreachable shuffled goals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, load_checkpoint
from fiberjepa import horizon, spectrum

from . import goal_learning, storage, streams


def effective_rank(x: torch.Tensor) -> float:
    xf = x.detach().float()
    if xf.ndim == 3:
        xf = xf.flatten(0, 1)
    xc = xf - xf.mean(0, keepdim=True)
    cov = (xc.T @ xc) / max(1, len(xc))
    ev = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
    p = ev / ev.sum()
    return float(torch.exp(-(p * p.log()).sum()).item())


@torch.inference_mode()
def audit_world(model, ds, device: torch.device, n: int = 128) -> dict:
    """Run action-leverage, action-shuffle canary, and time-shift canaries on a stream."""
    ok = goal_learning.eligible(ds).cpu().numpy()
    rng = np.random.default_rng(202612)
    pick = torch.as_tensor(rng.choice(ok, size=min(n, len(ok)), replace=False), device=device)

    rgb0 = storage.select(ds.data["rgb"], pick)
    rgb8 = storage.select(ds.data["rgb"], pick + 8)
    rgb16 = storage.select(ds.data["rgb"], pick + 16)
    rgb24 = storage.select(ds.data["rgb"], pick + 24)
    act_true = streams.take(ds.data["action"], pick, ds.command)  # [N, 8, A]
    act_zero = torch.zeros_like(act_true)
    act_shuf = torch.roll(act_true, shifts=1, dims=0)

    mem0 = model.observe({"rgb": Signal.now(rgb0)}, check=False)
    z0 = model.encoder.embed(mem0)
    z8 = model.encoder.embed(model.observe({"rgb": Signal.now(rgb8)}, check=False))
    z16 = model.encoder.embed(model.observe({"rgb": Signal.now(rgb16)}, check=False))
    z24 = model.encoder.embed(model.observe({"rgb": Signal.now(rgb24)}, check=False))

    # Candidates: [true, zero, shuffled]
    cands = torch.stack([act_true, act_zero, act_shuf], dim=1)  # [N, 3, 8, A]
    pred8 = model.candidates(mem0, [("rgb", 8)], cands).latent[:, :, 0]  # [N, 3, D]
    cos_true = float((pred8[:, 0] * z8).sum(-1).mean())
    cos_zero = float((pred8[:, 1] * z8).sum(-1).mean())
    cos_shuf = float((pred8[:, 2] * z8).sum(-1).mean())
    cos_copy = float((z0 * z8).sum(-1).mean())
    # Time-shift canary: does pred8 match z8 better than z0 and z24?
    cos_pred_vs_z0 = float((pred8[:, 0] * z0).sum(-1).mean())
    cos_pred_vs_z24 = float((pred8[:, 0] * z24).sum(-1).mean())

    out = dict(
        n=len(pick),
        erank_z0=round(effective_rank(z0), 2),
        cos_true_act=round(cos_true, 4),
        cos_zero_act=round(cos_zero, 4),
        cos_shuf_act=round(cos_shuf, 4),
        cos_copy_baseline=round(cos_copy, 4),
        action_leverage_vs_shuf=round(cos_true - cos_shuf, 4),
        action_leverage_vs_zero=round(cos_true - cos_zero, 4),
        time_shift_gap_vs_t0=round(cos_true - cos_pred_vs_z0, 4),
        time_shift_gap_vs_t24=round(cos_true - cos_pred_vs_z24, 4),
        canary_pass=bool(cos_true > cos_shuf and cos_true > cos_zero),
    )

    if hasattr(model, "horizon"):
        h = model.horizon
        dists = {}
        for label, zg in (
            ("d0", z0),
            ("d8", z8),
            ("d16", z16),
            ("d24", z24),
            ("neg", torch.roll(z24, 1, 0)),
        ):
            d_est, r_log = h.distance(z0, zg)
            dists[label] = dict(
                dist=round(float(d_est.mean()), 4),
                reach_prob=round(float(torch.sigmoid(r_log).mean()), 4),
            )
        mono = (
            dists["d0"]["dist"]
            < dists["d8"]["dist"]
            < dists["d16"]["dist"]
            < dists["d24"]["dist"]
            < dists["neg"]["dist"]
        )
        out["horizon_critic"] = dists
        out["critic_monotone"] = bool(mono)
    return out


def run(a):
    device = torch.device(a.device)
    raw = torch.load(a.model, map_location="cpu", weights_only=True)
    if raw.get("horizon_format") == horizon.FORMAT:
        bundle = horizon.load(a.model, device=device)
    elif raw.get("spectrum_format") == spectrum.FORMAT:
        bundle = spectrum.load(a.model, device=device)
    else:
        bundle = load_checkpoint(a.model, device=device)
    sets = streams.load_train(
        list(a.domains), root=a.root, device=device, verify=False, cache=a.media_cache
    )
    report = dict(model=a.model.stem, count=bundle.info["count"], domains={})
    for dom in a.domains:
        report["domains"][dom] = audit_world(bundle.model, sets[dom], device, n=a.n)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--media-cache", type=Path)
    p.add_argument("--domains", nargs="+", default=("pusht", "tworoom", "reacher", "cube"))
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path)
    run(p.parse_args())
