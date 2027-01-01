"""Train Unified Fiber-JEPA v2: combines Spectrum-JEPA + Fiber-INTACT-Horizon on one backbone.

Starts from a trained Spectrum-JEPA checkpoint (preserving its 8x8 visual pyramid and
multi-slot scene geometry), attaches HorizonHead (24 spatial keypoints + rectified-flow
fiber actor + quantile horizon critic + latent rollout), and trains with projected
continual rehearsal over ALL 11 prior sources + interleaved SpokenCOCO Spectrum rehearsal
so ONE compact ~7.6M-parameter checkpoint simultaneously excels at multimodal retrieval,
object probing, physical sensor/speech tasks, and RGB-only long-horizon visual control.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from fiberjepa import horizon, spectrum, unified

from . import (
    continual,
    goal_learning,
    horizon_fit,
    objective,
    spectrum_loss,
    spoken,
    streams,
    train,
)
from .download import digest
from .robot_data import ensure


def _make_optimizer(model, device, lr: float, spec_mult: float, head_mult: float):
    base_d, base_n, spec_d, spec_n, hor_d, hor_n = [], [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_d = p.ndim >= 2 and not name.endswith(".bias")
        if name.startswith("horizon."):
            (hor_d if is_d else hor_n).append(p)
        elif name.startswith("spectrum."):
            (spec_d if is_d else spec_n).append(p)
        else:
            (base_d if is_d else base_n).append(p)
    groups = [
        {"params": base_d, "weight_decay": 0.01, "lr": lr, "mult": 1.0},
        {"params": base_n, "weight_decay": 0.0, "lr": lr, "mult": 1.0},
        {"params": spec_d, "weight_decay": 0.01, "lr": lr * spec_mult, "mult": spec_mult},
        {"params": spec_n, "weight_decay": 0.0, "lr": lr * spec_mult, "mult": spec_mult},
        {"params": hor_d, "weight_decay": 0.01, "lr": lr * head_mult, "mult": head_mult},
        {"params": hor_n, "weight_decay": 0.0, "lr": lr * head_mult, "mult": head_mult},
    ]
    kwargs = {"fused": True} if device.type == "cuda" else {}
    return torch.optim.AdamW([g for g in groups if g["params"]], betas=(0.9, 0.95), **kwargs)


def step_unified(model, opt, sets, windows, images, old_plan, aux_plan, g, i, spec):
    device = g.device
    lr = train.schedule(i, spec["steps"], spec["lr"])
    for group in opt.param_groups:
        group["lr"] = lr * group["mult"]

    backbone_params = [
        p
        for n, p in model.named_parameters()
        if not n.startswith("spectrum.") and not n.startswith("horizon.")
    ]
    spec_params = list(model.spectrum.parameters())
    hor_params = list(model.horizon.parameters())

    opt.zero_grad(set_to_none=True)
    ctx = dict(device_type=device.type, enabled=spec["precision"] == "bf16", dtype=torch.bfloat16)
    idx = spec["seed"] * 10000019 + i

    # 1. Pillar 1 — 11 prior multimodal sources rehearsal
    previous, side = old_plan
    g.manual_seed(idx + 7305411)
    with torch.autocast(**ctx):
        reh_loss, _ = objective.batch_loss(
            model, sets[previous], spec["batch"], g, secondary=side, reciprocal=True
        )
    reh_loss.backward()
    stats = dict(old_loss=reh_loss.detach())
    g_reh = continual.save_gradients(backbone_params)

    # 2. Pillar 2 — Interleaved SpokenCOCO Spectrum rehearsal (dual-anchor orthogonal projection)
    do_spoken = (i % spec["spoken_every"]) == 0
    if do_spoken:
        s_batch = spectrum_loss.sample(
            images, spec["captions"], idx + 176569, device, spec["spectrum_rule"]
        )
        with torch.autocast(**ctx):
            s_loss, s_info = spectrum_loss.caption(
                model, s_batch, spoken.MODALITIES[i % 3], spec["spectrum_rule"]
            )
        s_loss.backward()
        stats["spoken_loss"] = s_loss.detach()
        stats["a2t"] = s_info["audio_to_text"].detach()
        stats["t2r"] = s_info["text_to_rgb"].detach()
        stats["r2t"] = s_info["rgb_to_text"].detach()
        torch.nn.utils.clip_grad_norm_(spec_params, 1.0, error_if_nonfinite=True)
        # Project SpokenCOCO backbone gradient onto 11-source rehearsal (balanced 1:1 anchor)
        spec_g = continual.install(backbone_params, g_reh, project=True)
        stats["spec_norm"] = spec_g["caption_norm"]
        g_anchor = continual.save_gradients(backbone_params)
    else:
        g_anchor = g_reh

    # 3. Pillar 3 — Multi-distance physical control & world-model rollout (Horizon)
    source, d = aux_plan
    g.manual_seed(idx + 313313)
    h_batch = horizon_fit.sample_horizon_batch(sets[source], windows[source], d, spec["batch"], g)
    with torch.autocast(**ctx):
        h_loss, h_info = horizon_fit.horizon_objective(model, *h_batch, d, g)
    h_loss.backward()
    stats.update({k: v.detach() for k, v in h_info.items()})

    # Project Horizon backbone gradient onto protected dual-anchor (11-source + SpokenCOCO)
    grad_info = continual.install(backbone_params, g_anchor, project=True)
    stats["goal_norm"] = grad_info.pop("caption_norm")
    stats.update(grad_info)
    torch.nn.utils.clip_grad_norm_(hor_params, 1.0, error_if_nonfinite=True)

    vals = torch.stack(list(stats.values())).float().tolist()
    ensure(all(math.isfinite(x) for x in vals), f"Nonfinite at step {i + 1}")
    opt.step()
    return dict(step=i + 1, lr=lr, **dict(zip(stats, vals, strict=True)))


def run(a):
    device = torch.device(a.device)
    train.setup(device, a.seed)
    out = a.output / (a.name + ".pt")
    log = a.logs / (a.name + ".json")
    ensure(not out.exists() and not log.exists(), "Output already exists")

    pack = spectrum.load(a.parent, device=device, sha256=a.sha256)
    a.mode = "projected"
    sets = continual.replay(a, pack, device)
    windows = {k: goal_learning.eligible(sets[k]) for k in goal_learning.SOURCES}
    images = spoken.load("train", a.spoken)
    old_plan = train.order(a.seed + 78615, a.steps, list(sets))
    aux_plan = horizon_fit.schedule(a.seed, a.steps)

    model = horizon.add(pack.model, keypoints=a.keypoints, hidden=a.hidden).train()
    for stem in (model.encoder.sensors.rgb, model.encoder.sensors.audio):
        stem.to(memory_format=torch.channels_last)

    spec = dict(
        parent=pack.info["sha256"],
        steps=a.steps,
        seed=a.seed,
        batch=a.batch,
        captions=a.captions,
        spoken_every=a.spoken_every,
        spectrum_rule=a.spectrum_rule,
        lr=a.lr,
        spec_lr_mult=a.spec_lr_mult,
        head_lr_mult=a.head_lr_mult,
        precision=a.precision,
        keypoints=a.keypoints,
        hidden=a.hidden,
        trainer=digest(Path(__file__)),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    )
    opt = _make_optimizer(model, device, a.lr, a.spec_lr_mult, a.head_lr_mult)
    gen = torch.Generator(device=device)
    print(a.name, "params", sum(p.numel() for p in model.parameters()), flush=True)

    origin = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    history = []
    for i in range(a.steps):
        row = step_unified(
            model, opt, sets, windows, images, old_plan[i], aux_plan[i], gen, i, spec
        )
        history.append(row)
        j = i + 1
        if j % a.report == 0 or j in (1, 16, a.steps):
            blk = history[max(0, j - a.report) :]
            avg = {
                k: round(float(np.mean([r[k] for r in blk if k in r])), 4)
                for k in (
                    "old_loss",
                    "flow_local",
                    "flow_goal",
                    "critic",
                    "lat_step",
                    "path_hit",
                    "a2t",
                    "t2r",
                    "r2t",
                )
                if any(k in r for r in blk)
            }
            peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0
            print(
                f"step {j} {avg} s/step {(time.perf_counter() - origin) / j:.4f} peak_GiB {peak:.3f}",
                flush=True,
            )

    raw = torch.load(a.parent, map_location="cpu", weights_only=True)
    raw.update(**unified.state(model), unified_v2_fit=spec)
    train.store(out, raw)
    check = unified.load(out)
    ensure(check.calibration == pack.calibration, "Reload calibration mismatch")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        json.dumps(
            dict(
                checkpoint=check.info["sha256"],
                count=check.info["count"],
                spec=spec,
                trace=history[-64:],
            ),
            indent=2,
        )
        + "\n"
    )
    print("Complete", out, check.info["sha256"], "params", check.info["count"], flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--sha256")
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--media-cache", type=Path)
    p.add_argument("--spoken", type=Path, default=Path("scratch/spoken"))
    p.add_argument("--output", type=Path, default=Path("models/multimodal"))
    p.add_argument("--logs", type=Path, default=Path("results/multimodal/unified_v2_fit"))
    p.add_argument("--steps", type=int, default=14000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--captions", type=int, default=512)
    p.add_argument("--spoken-every", type=int, default=2)
    p.add_argument("--spectrum-rule", choices=tuple(spectrum_loss.RULES), default="m4_pyr_ssl")
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--spec-lr-mult", type=float, default=0.5)
    p.add_argument("--head-lr-mult", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--report", type=int, default=256)
    p.add_argument("--keypoints", type=int, default=24)
    p.add_argument("--hidden", type=int, default=320)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
