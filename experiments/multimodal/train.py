"""Train a single multimodal checkpoint with deterministic per-step sampling.

Examples:
    python -m experiments.multimodal.train --name pilot --size micro --steps 512
    python -m experiments.multimodal.train --name pilot --size micro --steps 512 --resume
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import SIZES, FiberJEPA
from fiber.multimodal.actions import COORDINATES
from fiber.multimodal.paths import MODES as PATH_MODES
from fiber.multimodal.training.spherical import Spherical

from . import objective, streams
from .download import digest
from .robot_data import ensure


def schedule(index, total, peak):
    warm = max(1, min(1000, total // 12))
    if index < warm:
        return peak * (index + 1) / warm
    progress = (index + 1 - warm) / max(1, total - warm)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def order(seed, total, names):
    """A complete deterministic cycle contains every requested training source."""
    rng = np.random.default_rng([417920, seed])
    mix = [s for s in objective.MIX if s in names]
    ensure(set(mix) == set(names) and len(set(names)) == len(names), "Invalid domains")
    return [
        (str(s), bool(rng.integers(2)))
        for _ in range(math.ceil(total / len(mix)))
        for s in rng.permutation(mix)
    ][:total]


def source_hashes():
    files = sorted(Path("fiber/multimodal").glob("*.py"))
    files += [
        Path("experiments/multimodal") / (name + ".py")
        for name in ("download", "robot_data", "objective", "streams", "train", "intent", "storage")
    ]
    return {str(p): digest(p) for p in files}


def store(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    torch.save(data, tmp)
    os.replace(tmp, path)


def setup(device, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True


def metadata(a, ds, config, device):
    return dict(
        config=asdict(config),
        size=a.size,
        steps=a.steps,
        bs=a.batch,
        lr=a.lr,
        seed=a.seed,
        variant="aggregate" if a.aggregate_only else config.coordinates,
        reciprocal=a.reciprocal,
        clip=a.clip,
        probe=a.probe,
        mapped=a.media_cache is not None,
        precision=a.precision,
        training={k: d.sha256 for k, d in ds.items()},
        normalization={k: d.stats for k, d in ds.items() if k in streams.ALL},
        sources=source_hashes(),
        repacked=a.repacked,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    )


def matcher(mode, width, device, seed, position):
    if mode == "contrast":
        return objective.match
    if mode not in ("sphere", "blend"):
        raise ValueError("Unknown prediction objective")
    rng = (seed * 17000023 + position + 2118607) % (2**63 - 1)
    sphere = Spherical(width, device, rng)
    if mode == "sphere":
        return sphere

    def both(x, y, labels=None):
        standard, hit, _ = objective.match(x, y, labels)
        other, _, spread = sphere(x, y, labels)
        return 0.5 * (standard + other), hit, spread

    return both


def fit(a, *, replicas=None):
    leader = replicas is None or replicas.leader
    count_per_step = 1 if replicas is None else replicas.count
    if replicas is None and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("Use experiments.multimodal.distributed for multi-process training")
    ensure(
        a.steps >= 1
        and a.batch >= 2
        and 0 < a.lr < 0.05
        and min(a.report, a.save) > 0
        and a.seed >= 0
        and math.isfinite(a.clip)
        and a.clip > 0
        and a.probe >= 0,
        "Training settings",
    )
    ensure(a.name and a.name.replace("_", "").replace("-", "").isalnum(), "Use a local run name")
    device = torch.device(a.device)
    setup(device, a.seed)
    target = a.output / (a.name + ".pt")
    restart = a.work / (a.name + ".pt")
    ensure(not target.exists(), "A final checkpoint already exists")
    ensure(a.resume == restart.exists(), "Resume file status disagrees with --resume")
    if a.precision == "bf16":
        ensure(
            device.type == "cuda" and torch.cuda.is_bf16_supported(),
            "BF16 requires CUDA hardware support",
        )
    sets = streams.load_train(
        a.domains, root=a.root, device=device, verify=not a.repacked, cache=a.media_cache
    )
    if a.explore:
        ensure(
            a.motion and "tworoom" in sets and a.batch % 4 == 0,
            "Exploration needs motion, TwoRoom and a multiple of four",
        )
        sets["explore"] = streams.exploration(
            a.root, device, sets["tworoom"].stats, verify=not a.repacked, cache=a.media_cache
        )
    config = replace(
        SIZES[a.size],
        motion=a.motion,
        stereo="soundact" in a.domains,
        response=a.response,
        temporal=a.temporal,
        paths=a.paths,
        aggregate=a.aggregate_only,
        coordinates=a.coordinates,
    )
    spec = metadata(a, sets, config, device)
    if a.alignment != "contrast":
        file = Path("fiber/multimodal/training/spherical.py")
        spec["sources"][str(file)] = digest(file)
        spec["alignment"] = a.alignment
        spec["match_diagnostic"] = "cosine" if a.alignment == "sphere" else "top1"
    if replicas is not None:
        replicas.configure(spec, a, sets)
    model = FiberJEPA(config).train().to(device)
    for conv in (model.encoder.sensors.rgb, model.encoder.sensors.audio):
        conv.to(memory_format=torch.channels_last)
    count = sum(p.numel() for p in model.parameters())
    print(
        json.dumps(
            {
                "name": a.name,
                "count": count,
                "seed": a.seed,
                "hardware": spec["device"],
                "precision": a.precision,
                "batch": a.batch,
                "steps": a.steps,
            }
        ),
        flush=True,
    )
    reg = [p for p in model.parameters() if p.ndim > 1]
    other = [p for p in model.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": reg, "weight_decay": 0.04}, {"params": other, "weight_decay": 0.0}],
        betas=(0.9, 0.97),
        eps=1e-8,
        lr=a.lr,
        fused=(device.type == "cuda"),
    )
    start = 0
    rows = []
    if a.resume:
        snapshot = torch.load(restart, map_location="cpu", weights_only=True)
        ensure(snapshot["spec"] == spec, "Different training run")
        start = snapshot["completed"]
        model.load_state_dict(snapshot["model"], strict=True)
        optimizer.load_state_dict(snapshot["optimizer"])
        rows = snapshot["rows"]
        ensure(start == len(rows) and 0 < start <= a.steps, "Inconsistent recovery")
        print("Recovered", start, flush=True)
        del snapshot
    if replicas is not None:
        replicas.verify_model(model, start, restart if a.resume else None)
    g = torch.Generator(device=device)
    plan = order(a.seed, a.steps * count_per_step, list(sets))
    origin = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for i in range(start, a.steps):
        source, secondary = plan[i * count_per_step]
        lr = schedule(i, a.steps, a.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        if replicas is not None:
            metrics = replicas.backward(model, sets, plan, i, g, a)
        else:
            g.manual_seed((a.seed * 10000019 + 971431 + i) % (2**63 - 1))
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=a.precision == "bf16"
            ):
                loss, metrics = objective.batch_loss(
                    model,
                    sets[source],
                    a.batch,
                    g,
                    secondary=secondary,
                    aggregate_only=a.aggregate_only,
                    reciprocal=a.reciprocal,
                    matcher=matcher(a.alignment, config.latent, device, a.seed, i),
                )
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=a.clip, error_if_nonfinite=True
        )
        info = (
            torch.stack([norm.detach(), *[v.detach() for v in metrics.values()]]).float().tolist()
        )
        if not all(math.isfinite(x) for x in info):
            raise FloatingPointError(f"Nonfinite update {i}")
        step = i + 1
        probe = a.probe > 0 and (step % a.probe == 0 or step in (1, 16, a.steps))
        if probe:
            before = torch.cat([p.detach().flatten() for p in model.parameters()])
        optimizer.step()
        if probe:
            after = torch.cat([p.detach().flatten() for p in model.parameters()])
            ratio = float((after - before).norm() / before.norm().clamp_min(1e-12))
            if not math.isfinite(ratio):
                raise FloatingPointError(f"Nonfinite optimizer step {step}")
            del before, after
        row = dict(
            step=step,
            source=source,
            secondary=secondary,
            lr=lr,
            gradient=info[0],
            **dict(zip(metrics, info[1:], strict=True)),
        )
        if probe:
            row["relative_update"] = ratio
        if replicas is not None:
            row.update(replicas.description(plan, i))
        rows.append(row)
        if leader and (step % a.report == 0 or step == a.steps or step in (1, 16)):
            recent = rows[max(start, step - a.report) :]
            elapsed = time.perf_counter() - origin
            speed = (step - start) * a.batch * count_per_step / max(elapsed, 1e-5)
            peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0
            print(
                "step",
                step,
                "loss",
                round(float(np.mean([r["loss"] for r in recent])), 5),
                "grad",
                round(info[0], 4),
                "examples/s",
                round(speed, 1),
                "seconds",
                round(elapsed, 2),
                "peak_GiB",
                round(peak, 3),
                flush=True,
            )
        if leader and (step % a.save == 0 or step == a.stop):
            store(
                restart,
                dict(
                    spec=spec,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    rows=rows,
                    completed=step,
                ),
            )
        if step == a.stop and step < a.steps:
            if replicas is not None:
                replicas.verify_model(model, step)
            print("Stopped at requested training boundary", step, flush=True)
            return
    if replicas is not None:
        replicas.verify_model(model, a.steps)
        if not leader:
            return
    weights = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    ensure(all(torch.isfinite(v).all() for v in weights.values()), "Invalid final weights")
    store(
        target,
        dict(format="fiber-multimodal-v1", model=weights, step=a.steps - 1, count=count, **spec),
    )
    log = a.logs / (a.name + ".json")
    log.parent.mkdir(parents=True, exist_ok=True)
    temp = log.with_suffix(".partial")
    temp.write_text(
        json.dumps(
            dict(training=spec, count=count, checkpoint=digest(target), trace=rows),
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    )
    os.replace(temp, log)
    print("Complete", target, digest(target), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--output", type=Path, default=Path("models/multimodal"))
    p.add_argument("--work", type=Path, default=Path("scratch/resume"))
    p.add_argument("--logs", type=Path, default=Path("results/multimodal/train"))
    p.add_argument("--name", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--precision",
        choices=("fp32", "bf16"),
        default="bf16" if torch.cuda.is_available() else "fp32",
    )
    p.add_argument("--size", choices=SIZES, default="micro")
    p.add_argument(
        "--alignment",
        choices=("contrast", "sphere", "blend"),
        default="contrast",
        help="Compare the standard retrieval objective to spherical predictive alignment.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--steps", type=int, default=16384)
    p.add_argument("--domains", choices=streams.ALL, nargs="+", default=list(streams.STANDARD))
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--clip", type=float, default=1.0, help="Global L2 norm limit before AdamW")
    p.add_argument(
        "--probe", type=int, default=0, help="Log the relative optimizer update every N steps"
    )
    p.add_argument("--report", type=int, default=128)
    p.add_argument("--save", type=int, default=1024)
    p.add_argument("--stop", type=int)
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument(
        "--coordinates",
        choices=COORDINATES,
        default="fiber",
        help="Ordered command comparison. The three alternatives require --motion.",
    )
    p.add_argument(
        "--paths",
        choices=PATH_MODES,
        default="none",
        help="Use endpoint differences or add oriented areas in observation space.",
    )
    p.add_argument(
        "--motion",
        action="store_true",
        help="Use rates, ordered area, paired effects and direction cues",
    )
    p.add_argument("--response", action="store_true", help="Learn a shared finite impulse response")
    p.add_argument(
        "--temporal", action="store_true", help="Summarize numeric motion over up to 64 timestamps"
    )
    p.add_argument(
        "--explore", action="store_true", help="Add matched random TwoRoom interventions"
    )
    p.add_argument(
        "--reciprocal",
        action="store_true",
        help="Predict missing modalities in both directions and future contact, sound and action codes",
    )
    p.add_argument(
        "--media-cache",
        type=Path,
        help="Unpack media once, then map and stage sampled rows on demand",
    )
    p.add_argument("--repacked", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p


if __name__ == "__main__":
    fit(parser().parse_args())
