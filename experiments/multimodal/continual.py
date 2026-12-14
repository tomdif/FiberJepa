"""Update all weights on spoken image captions with paired rehearsal of prior skills.

Example:
  python -m experiments.multimodal.continual models/multimodal/unified_s0.pt \
    --name shared12_s0 --mode projected --seed 0

A training step draws one heterogeneous rehearsal batch and a separate
caption batch. A single optimizer updates a single predictive model.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint

from . import objective, spoken, spoken_data, spoken_objective, streams, train
from .download import digest
from .robot_data import ensure

MODES = ("projected", "sum", "captions", "bridge")


@torch.no_grad()
def combine(old, new, project):
    """Clip each gradient, optionally discard the part opposing rehearsal, and cap the sum.

    This is a first-order constraint in *gradient* space. Adaptive momentum
    and future examples can still change any task's performance.
    """
    ensure(old.shape == new.shape and old.ndim == 1, "Incompatible gradients")
    n, m = torch.linalg.vector_norm(old), torch.linalg.vector_norm(new)
    x = old / n.clamp_min(1.0)
    y = new / m.clamp_min(1.0)
    dot = torch.dot(x, y)
    cosine = dot / (n.clamp_max(1) * m.clamp_max(1)).clamp_min(1e-12)
    if project:
        y = y - dot.clamp_max(0) / torch.dot(x, x).clamp_min(1e-12) * x
    grad = x + y
    size = torch.linalg.vector_norm(grad)
    return grad / size.clamp_min(1.0), dict(
        rehearsal_norm=n, caption_norm=m, cosine=cosine, preclip=size
    )


def save_gradients(params):
    result = [p.grad for p in params]
    for p in params:
        p.grad = None
    return result


def install(params, old, project):
    """Only update tensors which actually participated in at least one loss."""
    live = [
        (p, g, p.grad)
        for p, g in zip(params, old, strict=True)
        if g is not None or p.grad is not None
    ]
    ensure(live, "No gradients")

    def flat(i):
        return torch.cat(
            [a[i].reshape(-1) if a[i] is not None else a[0].new_zeros(a[0].numel()) for a in live]
        )

    merged, stats = combine(flat(1), flat(2), project)
    for (p, _, _), v in zip(live, merged.split([q[0].numel() for q in live]), strict=True):
        # The fused CUDA optimizer needs the same per-parameter memory
        # format as the weights. Convolution kernels use channels-last.
        weight = v.view_as(p)
        p.grad = weight if weight.stride() == p.stride() else torch.empty_like(p).copy_(weight)
    return stats


def update(model, optimizer, images, prior, g, step, settings):
    mode = settings["mode"]
    seed = settings["seed"]
    batch = settings["batch"]
    other = settings["captions"]
    params = list(model.parameters())
    device = params[0].device
    lr = train.schedule(step, settings["steps"], settings["lr"])
    for group in optimizer.param_groups:
        group["lr"] = lr
    autocast = dict(
        device_type=device.type, dtype=torch.bfloat16, enabled=settings["precision"] == "bf16"
    )
    optimizer.zero_grad(set_to_none=True)
    caption_seed = seed * 10000019 + 176569 + step
    replay_seed = seed * 10000019 + 4341001 + step
    values = {}
    if prior is not None:
        ds, secondary = prior
        g.manual_seed(replay_seed)
        with torch.autocast(**autocast):
            loss, metrics = objective.batch_loss(
                model, ds, batch, g, secondary=secondary, reciprocal=True
            )
        loss.backward()
        values.update({"old_" + k: v.detach() for k, v in metrics.items()})
        old = save_gradients(params)
    else:
        old = [None] * len(params)
    signals = images.sample(other, caption_seed, device)
    target = spoken.MODALITIES[step % 3]
    with torch.autocast(**autocast):
        current, info = spoken_objective.batch(model, signals, omit=target, bridge=mode == "bridge")
    current.backward()
    values.update({k: v.detach() for k, v in info.items()})
    values.update(install(params, old, project=mode in ("projected", "bridge")))
    z = torch.stack(list(values.values())).float().tolist()
    ensure(all(math.isfinite(v) for v in z), f"Numerical failure at step {step + 1}")
    probe = (step + 1) % settings["probe"] == 0 or step + 1 in (1, 16, settings["steps"])
    if probe:
        before = torch.cat([p.detach().flatten() for p in params])
    optimizer.step()
    result = dict(
        step=step + 1,
        lr=lr,
        source=ds.name if prior else None,
        secondary=bool(secondary) if prior else None,
        **dict(zip(values, z, strict=True)),
    )
    if probe:
        after = torch.cat([p.detach().flatten() for p in params])
        relative = float((after - before).norm() / before.norm().clamp_min(1e-12))
        ensure(math.isfinite(relative), "Nonfinite update")
        result["relative_update"] = relative
    return result


def code():
    return {
        **train.source_hashes(),
        **{
            "experiments/multimodal/" + n + ".py": digest(
                Path("experiments/multimodal") / (n + ".py")
            )
            for n in ("spoken", "spoken_data", "spoken_objective", "continual")
        },
    }


def replay(a, pack, device):
    if a.mode == "captions":
        return {}
    ensure(set(pack.calibration) == set(streams.ALL), "Need eleven-source initialization")
    sets = streams.load_train(
        list(streams.ALL), root=a.root, device=device, verify=True, cache=a.media_cache
    )
    sets["explore"] = streams.exploration(
        a.root, device, sets["tworoom"].stats, cache=a.media_cache
    )
    ensure(pack.info["training"] == {k: v.sha256 for k, v in sets.items()}, "Data changed")
    ensure(
        all(v.stats == sets[k].stats for k, v in pack.calibration.items()), "Calibration changed"
    )
    return sets


def optimize(model, device):
    return torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": 0.04},
            {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0},
        ],
        lr=1e-4,
        eps=1e-8,
        betas=(0.9, 0.97),
        fused=(device.type == "cuda"),
    )


def run(a):
    ensure(
        a.name
        and a.name.replace("_", "").isalnum()
        and a.mode in MODES
        and 0 < a.lr < 0.01
        and min(a.captions, a.steps, a.batch, a.save, a.report, a.probe) > 0
        and a.batch % 4 == 0
        and a.seed >= 0,
        "Training settings",
    )
    final = a.output / (a.name + ".pt")
    log = a.log / (a.name + ".json")
    resume = a.work / (a.name + ".pt")
    ensure(
        not final.exists() and not log.exists() and resume.exists() == a.resume,
        "Output exists or inconsistent resume",
    )
    device = torch.device(a.device)
    train.setup(device, a.seed)
    if a.precision == "bf16":
        ensure(device.type == "cuda" and torch.cuda.is_bf16_supported(), "CUDA BF16 required")
    pack = load_checkpoint(a.parent, device=device, sha256=a.sha256)
    ensure(
        pack.model.refiner is None and "continuation" not in pack.info,
        "Start from a frozen first-stage checkpoint",
    )
    old = replay(a, pack, device)
    images = spoken.load("train", a.spoken)
    spec = dict(
        parent=pack.info["sha256"],
        mode=a.mode,
        seed=a.seed,
        batch=a.batch,
        captions=a.captions,
        lr=a.lr,
        steps=a.steps,
        probe=a.probe,
        precision=a.precision,
        torch=str(torch.__version__),
        source=digest(spoken_data.INDEX),
        code=code(),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    )
    model = pack.model.train()
    for conv in (model.encoder.sensors.rgb, model.encoder.sensors.audio):
        conv.to(memory_format=torch.channels_last)
    optimizer = optimize(model, device)
    history = []
    if a.resume:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=True)
        ensure(checkpoint["spec"] == spec, "Different continuation")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        ensure(len(history) == checkpoint["steps"] <= a.steps, "Truncated recovery")
        del checkpoint
    plan = train.order(a.seed + 30017, a.steps, list(old)) if old else [None] * a.steps
    g = torch.Generator(device=device)
    start = len(history)
    origin = time.perf_counter()
    print(a.name, pack.info["count"], spec["parent"], len(images.owner), "recordings", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for i in range(start, a.steps):
        task = plan[i]
        trial = update(
            model, optimizer, images, (old[task[0]], task[1]) if task else None, g, i, spec
        )
        history.append(trial)
        j = i + 1
        if j % a.report == 0 or j in (1, 16, a.steps):
            recent = history[max(start, j - a.report) :]
            elapsed = time.perf_counter() - origin
            print(
                "step",
                j,
                "loss",
                round(np.mean([v["loss"] for v in recent]), 4),
                "photo_text",
                round(np.mean([v["rgb_to_text"] for v in recent]), 4),
                "audio_text",
                round(np.mean([v["audio_to_text"] for v in recent]), 4),
                "seconds",
                round(elapsed, 1),
                "sec/step",
                round(elapsed / (j - start), 4),
                "peak_GiB",
                round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
                if device.type == "cuda"
                else None,
                flush=True,
            )
        if j % a.save == 0 or j == a.stop:
            train.store(
                resume,
                dict(
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    steps=j,
                    history=history,
                    spec=spec,
                ),
            )
        if j == a.stop and j < a.steps:
            return
    # Keep both stages explicit. The original calibration continues to apply.
    result = torch.load(a.parent, map_location="cpu", weights_only=True)
    ensure(digest(a.parent) == spec["parent"], "Parent changed during training")
    result.update(
        model={k: t.detach().cpu().contiguous() for k, t in model.state_dict().items()},
        continuation=spec,
    )
    ensure(
        all(torch.isfinite(t).all() for t in result["model"].values()), "Nonfinite final tensors"
    )
    train.store(final, result)
    check = load_checkpoint(final)
    ensure(
        check.info["continuation"] == spec and check.calibration == pack.calibration,
        "Changed configuration",
    )
    log.parent.mkdir(exist_ok=True, parents=True)
    record = dict(
        checkpoint=check.info["sha256"], count=check.info["count"], continuation=spec, trace=history
    )
    with log.open("x") as f:
        f.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    print("Complete", final, check.info["sha256"], flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--name", required=True)
    p.add_argument("--mode", choices=MODES, default="projected")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--captions", type=int, default=256)
    p.add_argument(
        "--precision",
        choices=("bf16", "fp32"),
        default="bf16" if torch.cuda.is_available() else "fp32",
    )
    p.add_argument("--lr", type=float, default=0.00025)
    p.add_argument("--steps", type=int, default=26624)
    p.add_argument("--report", type=int, default=256)
    p.add_argument("--save", type=int, default=2048)
    p.add_argument("--probe", type=int, default=64)
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--spoken", type=Path, default=spoken_data.ROOT)
    p.add_argument("--media-cache", type=Path, default=Path("scratch/media59"))
    p.add_argument("--output", type=Path, default=Path("models/multimodal"))
    p.add_argument("--log", type=Path, default=Path("results/multimodal/continual"))
    p.add_argument("--work", type=Path, default=Path("scratch/resume"))
    p.add_argument("--stop", type=int)
    p.add_argument("--resume", action="store_true")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
