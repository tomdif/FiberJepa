"""Fit one shared numeric readout on training windows with a frozen predictive model.

Both variants receive the exact same precomputed training observations and
original physical forecasts. Only one gate additionally receives the JEPA
prediction. Neither the source name nor a task index is a feature.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fiber.multimodal import load_checkpoint
from fiber.multimodal.refinement import Inputs, Refiner
from fiber.multimodal.signals import CHANNELS

from . import streams, train
from .download import digest
from .robot_data import ensure

MODES = ("local", "latent")


class Examples(NamedTuple):
    inputs: Inputs
    target: torch.Tensor
    scale: torch.Tensor


class Capture(nn.Module):
    """Observe the exact readout boundary without changing predictions."""

    def forward(self, record):
        self.value = record
        return record.motion[..., 0, :]


def checksum(t):
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


def stack(records):
    return Inputs(*(torch.cat(parts) for parts in zip(*records, strict=True)))


@torch.no_grad()
def collect(model, ds, count, chunk, seed):
    ensure(
        model.refiner is None and model.config.response and not model.training,
        "Expected frozen response model",
    )
    g = torch.Generator(device=ds.device).manual_seed(seed)
    rows = ds.random(count, g)
    # Known past actions remain in the observation even when the future is passive.
    present = torch.rand(count, device=ds.device, generator=g) >= 0.25
    tap = Capture()
    model.refiner = tap
    records = []
    targets = []
    try:
        for r, available in zip(rows.split(chunk), present.split(chunk), strict=True):
            w = ds.window(r)
            keys = [k for k in ("state", "touch") if k in w.future]
            ask = [(k, h) for k in keys for h in streams.HORIZONS]
            model(
                w.history,
                ask,
                w.plan,
                present=available if w.plan is not None else None,
                check=False,
            )
            records.append(tap.value)
            target = []
            for k in keys:
                y = w.future[k] - w.history[k].values[:, -1:]
                target.append(F.pad(y, (0, CHANNELS - y.size(-1))))
            targets.append(torch.cat(target, 1))
    finally:
        model.refiner = None
    data = stack(records)
    y = torch.cat(targets)
    valid = data.valid
    # Only the training loss uses this scale. No calibration coefficients
    # are passed to the predictor, saved as model inputs or fitted on evaluation.
    rms = ((y.square() * valid).sum(0) / valid.sum(0).clamp_min(1)).sqrt()
    scale = rms.clamp(0.02, 2.0)
    ensure(valid.any(-1).all() and torch.isfinite(y).all(), "Invalid supervision")
    spec = dict(
        rows=checksum(rows),
        available=checksum(present),
        measurements=len(y),
        predictions=len(y) * y.size(1),
        active=int(valid.sum()),
        training=ds.sha256,
        scale=scale.tolist(),
    )
    return Examples(data, y, scale), spec


def select(data, idx):
    return Examples(
        Inputs(*(x.index_select(0, idx) for x in data.inputs)),
        data.target.index_select(0, idx),
        data.scale,
    )


def objective(readout, examples):
    x, y, scale = examples
    error = (readout(x) - y) / scale
    scaled = F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.4, reduction="none")
    mask = x.valid.float()
    return (scaled * mask).sum() / mask.sum().clamp_min(1)


def fit(spec, sets, args, mode):
    # Restart the random streams so both controls see every example in the same order.
    device = torch.device(args.device)
    train.setup(device, args.seed)
    module = Refiner(spec["latent"], spec["order"], mode).to(device)
    rng = np.random.default_rng([4205, args.seed])
    gen = torch.Generator(device=device).manual_seed(42617 + args.seed)
    optimizer = torch.optim.AdamW(
        module.parameters(),
        lr=args.lr,
        weight_decay=0.01,
        betas=(0.9, 0.97),
        fused=device.type == "cuda",
    )
    history = []
    origin = time.perf_counter()
    for i in range(args.steps):
        if i % len(sets) == 0:
            order = rng.permutation(list(sets))
        name = str(order[i % len(sets)])
        source = sets[name]
        ids = torch.randint(len(source.target), (args.batch,), generator=gen, device=device)
        batch = select(source, ids)
        lr = train.schedule(i, args.steps, args.lr)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss = objective(module, batch)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        values = torch.stack((loss.detach(), gradient)).tolist()
        ensure(all(math.isfinite(v) for v in values), "Invalid update")
        history.append(dict(step=i + 1, source=name, loss=values[0], gradient=values[1], lr=lr))
        if (i + 1) % 1024 == 0 or i + 1 == args.steps:
            print(
                mode,
                i + 1,
                round(np.mean([v["loss"] for v in history[-512:]]), 5),
                round(time.perf_counter() - origin, 1),
                "seconds",
                flush=True,
            )
    return module.eval().cpu(), history


def export(parent, readout, trace, mode, config, args):
    name = args.name + "_" + mode
    path = args.output / (name + ".pt")
    log = args.logs / (name + ".json")
    data = torch.load(parent, map_location="cpu", weights_only=True)
    ensure(data["config"].get("refinement", "none") == "none", "Already refined")
    data["config"]["refinement"] = mode
    count = sum(p.numel() for p in readout.parameters())
    data["count"] += count
    data["refinement"] = dict(**config, mode=mode, parameters=count)
    data["model"].update({"refiner." + k: v for k, v in readout.state_dict().items()})
    train.store(path, data)
    pack = load_checkpoint(path)
    original = load_checkpoint(parent)
    state = pack.model.state_dict()
    ensure(
        all(torch.equal(v, state[k]) for k, v in original.model.state_dict().items()),
        "Changed backbone",
    )
    report = dict(
        checkpoint=pack.info["sha256"],
        count=pack.info["count"],
        refinement=pack.info["refinement"],
        trace=trace,
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x") as f:
        f.write(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    print("Saved", name, report["count"], report["checkpoint"], flush=True)


def run(args):
    ensure(
        args.name
        and args.name.replace("_", "").isalnum()
        and min(args.samples, args.steps, args.batch, args.chunk) > 0
        and 0 < args.lr < 0.01
        and args.seed >= 0,
        "Training settings",
    )
    for mode in MODES:
        ensure(
            not (args.output / (args.name + "_" + mode + ".pt")).exists()
            and not (args.logs / (args.name + "_" + mode + ".json")).exists(),
            "Choose a new experiment name",
        )
    device = torch.device(args.device)
    train.setup(device, args.seed)
    pack = load_checkpoint(args.parent, device=device)
    info = pack.info
    model = pack.model.requires_grad_(False).eval()
    config = dict(
        parent=info["sha256"],
        seed=args.seed,
        samples=args.samples,
        steps=args.steps,
        batch=args.batch,
        chunk=args.chunk,
        lr=args.lr,
        torch=str(torch.__version__),
        code={**train.source_hashes(), "experiments/multimodal/refine.py": digest(Path(__file__))},
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        sources={},
    )
    sets = {}
    for i, name in enumerate(streams.ALL):
        if name not in pack.calibration or "state" not in pack.calibration[name].stats:
            continue
        ds = streams.load(name, root=args.root, device=device, cache=args.media_cache)
        ensure(
            ds.sha256 == info["training"][name] and ds.stats == pack.calibration[name].stats,
            "Training mismatch",
        )
        sets[name], config["sources"][name] = collect(
            model, ds, args.samples, args.chunk, args.seed + 387 * i
        )
        del ds
        print(name, len(sets[name].target), config["sources"][name]["predictions"], flush=True)
    ensure(len(sets) > 0, "Missing numeric streams")
    del model, pack
    for mode in MODES:
        head, rows = fit(info["config"], sets, args, mode)
        export(args.parent, head, rows, mode, config, args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--output", type=Path, default=Path("models/multimodal"))
    p.add_argument("--logs", type=Path, default=Path("results/multimodal/refinement"))
    p.add_argument("--media-cache", type=Path, default=Path("scratch/media59"))
    p.add_argument("--steps", type=int, default=12288)
    p.add_argument("--samples", type=int, default=32768)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--seed", type=int, default=39)
    p.add_argument("--lr", type=float, default=0.001)
    run(p.parse_args())
