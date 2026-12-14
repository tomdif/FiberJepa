"""Learn from several views of one event while rehearsing physical, acoustic and language skills."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from fiber.multimodal import load_checkpoint

from . import (
    audit,
    consensus,
    continual,
    goal_learning,
    objective,
    spoken,
    spoken_data,
    streams,
    train,
)
from .download import digest
from .robot_data import ensure

STEPS = 3120
RATE = 0.0002
GOAL_MODES = ("none", "slots", "short", "cue")
ROOT = audit.ROOT / "consolidation"


def code():
    return {
        **continual.code(),
        **{
            "experiments/multimodal/" + k + ".py": digest(
                Path("experiments/multimodal") / (k + ".py")
            )
            for k in ("consensus", "consolidate", "goal_learning")
        },
    }


def goal_at(spec):
    steps = spec["steps"]
    if spec["goals"] == "none":
        return [(None, None)] * steps
    period = spec["period"]
    todo = goal_learning.schedule(spec["seed"] + 53, steps // period, spec["goals"])
    return [
        todo[(i + 1) // period - 1] if (i + 1) % period == 0 else (None, None) for i in range(steps)
    ]


def project(params, first, tag):
    raw = continual.install(params, first, project=True)
    return {
        tag + "_norm": raw["caption_norm"],
        tag + "_input": raw["rehearsal_norm"],
        tag + "_cosine": raw["cosine"],
        tag + "_preclip": raw["preclip"],
    }


def update(model, readout, optimizer, sets, valid, images, targets, old, goals, g, i, spec):
    """One optimizer step, with one current predictor for all objectives."""
    params = list(model.parameters())
    device = g.device
    autocast = dict(
        device_type=device.type, dtype=torch.bfloat16, enabled=spec["precision"] == "bf16"
    )
    j = i + 1
    seed = spec["seed"] * 10000019 + i
    lr = train.schedule(i, spec["steps"], spec["lr"])
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    previous, secondary = old
    g.manual_seed(673113 + seed)
    with torch.autocast(**autocast):
        old_loss, _ = objective.batch_loss(
            model, sets[previous], spec["batch"], g, secondary=secondary, reciprocal=True
        )
    old_loss.backward()
    stats = dict(old_loss=old_loss.detach())
    source, d = goals
    if source is not None:
        first = continual.save_gradients(params)
        g.manual_seed(793855 + seed)
        inputs = goal_learning.examples(sets[source], valid[source], d, spec["batch"], g)
        with torch.autocast(**autocast):
            loss, data = goal_learning.objective_pair(model, *inputs, spec["goals"] != "cue", g)
        loss.backward()
        stats.update({k: v.detach() for k, v in data.items()})
        stats.update(project(params, first, "goal"))
    first = continual.save_gradients(params)
    signals, word = consensus.draw(images, spec["captions"], 993251 + seed, device, targets)
    omit = spoken.MODALITIES[i % 3]
    with torch.autocast(**autocast):
        caption, summary = consensus.loss(model, signals, omit, readout, word)
    caption.backward()
    stats.update({k: v.detach() for k, v in summary.items()})
    stats.update(project(params, first, "caption"))
    if readout is not None:
        stats["readout_norm"] = torch.nn.utils.clip_grad_norm_(
            readout.parameters(), 1.0, error_if_nonfinite=True
        )
    values = torch.stack(list(stats.values())).float().tolist()
    ensure(all(math.isfinite(v) for v in values), f"Nonfinite statistic at update {j}")
    probe = j % spec["probe"] == 0 or j in (1, 16, spec["steps"])
    if probe:
        before = torch.cat([p.detach().flatten() for p in params])
    optimizer.step()
    record = dict(
        step=j,
        lr=lr,
        source=previous,
        secondary=secondary,
        practice=source,
        distance=d,
        **dict(zip(stats, values, strict=True)),
    )
    if probe:
        after = torch.cat([p.detach().flatten() for p in params])
        rate = float((after - before).norm() / before.norm().clamp_min(1e-12))
        ensure(math.isfinite(rate), "Invalid weight update")
        record["relative_update"] = rate
    return record


def fit(a):
    ensure(
        a.name
        and a.name.replace("_", "").isalnum()
        and a.mode in consensus.MODES
        and a.goals in GOAL_MODES
        and 0 < a.lr < 0.01
        and a.seed >= 0
        and a.batch >= goal_learning.OPTIONS
        and a.batch % 4 == 0
        and a.captions >= 2
        and min(a.steps, a.report, a.probe, a.save) > 0
        and 0 < a.period <= a.steps
        and (a.stop is None or 0 < a.stop <= a.steps),
        "Training settings",
    )
    out = a.output / (a.name + ".pt")
    log = a.logs / (a.name + ".json")
    work = a.work / (a.name + ".pt")
    ensure(
        not out.exists() and not log.exists() and work.exists() == a.resume,
        "Output or resume conflict",
    )
    device = torch.device(a.device)
    train.setup(device, a.seed)
    if a.precision == "bf16":
        ensure(device.type == "cuda" and torch.cuda.is_bf16_supported(), "CUDA BF16 required")
    pack = load_checkpoint(a.parent, device=device, sha256=a.sha256)
    ensure(pack.model.refiner is None and "consolidation" not in pack.info, "Unexpected parent")
    model = pack.model.train()
    for k in (model.encoder.sensors.rgb, model.encoder.sensors.audio):
        k.to(memory_format=torch.channels_last)
    sets = continual.replay(a, pack, device)
    valid = (
        {}
        if a.goals == "none"
        else {k: goal_learning.eligible(sets[k]) for k in goal_learning.SOURCES}
    )
    images = spoken.load("train", a.spoken)
    targets = None
    readout = None
    if a.mode != "plain":
        targets = consensus.build(images, a.mode, device)
        readout = consensus.Readout(model.config.latent, targets.words).to(device)
    all_weights = nn.ModuleList([model] + ([readout] if readout is not None else []))
    optimizer = continual.optimize(all_weights, device)
    spec = dict(
        parent=pack.info["sha256"],
        mode=a.mode,
        goals=a.goals,
        period=a.period,
        seed=a.seed,
        batch=a.batch,
        captions=a.captions,
        lr=a.lr,
        probe=a.probe,
        steps=a.steps,
        precision=a.precision,
        source=digest(spoken_data.INDEX),
        code=code(),
        targets=targets.info if targets is not None else None,
        auxiliary=sum(p.numel() for p in readout.parameters()) if readout is not None else 0,
        eligible={k: len(v) for k, v in valid.items()},
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    )
    history = []
    if a.resume:
        snapshot = torch.load(work, map_location="cpu", weights_only=True)
        ensure(snapshot["config"] == spec, "Different settings")
        all_weights.load_state_dict(snapshot["model"])
        optimizer.load_state_dict(snapshot["optimizer"])
        history = snapshot["trace"]
        ensure(0 < len(history) == snapshot["steps"] <= a.steps, "Incomplete history")
        del snapshot
    old = train.order(a.seed + 107113, a.steps, list(sets))
    aux = goal_at(spec)
    g = torch.Generator(device=device)
    start = len(history)
    print(a.name, spec["parent"], spec["targets"], spec["eligible"], flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    begin = time.perf_counter()
    for i in range(start, a.steps):
        row = update(
            model, readout, optimizer, sets, valid, images, targets, old[i], aux[i], g, i, spec
        )
        history.append(row)
        j = i + 1
        if j % a.report == 0 or j in (1, 16, a.steps):
            recent = history[max(start, j - a.report) :]
            keys = (
                "old_loss",
                "loss",
                "rgb_to_text",
                "audio_to_rgb",
                "audio_to_text",
                "word_hit",
                "control",
            )
            stats = {
                k: round(float(np.mean([x[k] for x in recent if k in x])), 5)
                for k in keys
                if any(k in x for x in recent)
            }
            print(
                "step",
                j,
                stats,
                "s/step",
                round((time.perf_counter() - begin) / (j - start), 4),
                "peak_GiB",
                round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
                if device.type == "cuda"
                else None,
                flush=True,
            )
        if j % a.save == 0 or j == a.stop:
            train.store(
                work,
                dict(
                    model=all_weights.state_dict(),
                    optimizer=optimizer.state_dict(),
                    steps=j,
                    trace=history,
                    config=spec,
                ),
            )
        if j == a.stop and j < a.steps:
            return
    # The training-only readout and its vocabulary are deliberately excluded.
    out_data = torch.load(a.parent, map_location="cpu", weights_only=True)
    ensure(digest(a.parent) == spec["parent"], "Parent changed")
    out_data.update(
        model={k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
        consolidation=spec,
    )
    ensure(
        all(torch.isfinite(t).all() for t in out_data["model"].values()), "Nonfinite final weights"
    )
    train.store(out, out_data)
    final = load_checkpoint(out)
    ensure(
        final.info["consolidation"] == spec
        and final.calibration == pack.calibration
        and final.info["count"] == pack.info["count"],
        "Unexpected export",
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x") as f:
        json.dump(
            dict(
                config=spec,
                checkpoint=final.info["sha256"],
                count=final.info["count"],
                trace=history,
            ),
            f,
            allow_nan=False,
            separators=(",", ":"),
        )
        f.write("\n")
    print("Complete", out, final.info["sha256"], flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--sha256")
    p.add_argument("--mode", choices=consensus.MODES, default="group")
    p.add_argument("--goals", choices=GOAL_MODES, default="none")
    p.add_argument("--period", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=RATE)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--captions", type=int, default=256)
    p.add_argument("--probe", type=int, default=64)
    p.add_argument("--report", type=int, default=260)
    p.add_argument("--save", type=int, default=1040)
    p.add_argument("--stop", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--precision",
        choices=("fp32", "bf16"),
        default="bf16" if torch.cuda.is_available() else "fp32",
    )
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--spoken", type=Path, default=spoken_data.ROOT)
    p.add_argument("--media-cache", type=Path, default=Path("scratch/media59"))
    p.add_argument("--output", type=Path, default=audit.MODELS)
    p.add_argument("--work", type=Path, default=Path("scratch/resume"))
    p.add_argument("--logs", type=Path, default=ROOT)
    return p


if __name__ == "__main__":
    fit(parser().parse_args())
