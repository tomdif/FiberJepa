"""Continue one joint predictor on speech, photography and narrated robot behavior.

A step starts with the previous interleaved sensor training distribution.
Alternate captions and optional inverse dynamics. Then add one batch of robot
language and optional future prediction. Share all inference weights throughout.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from fiber.multimodal import FiberJEPA, load_checkpoint
from fiber.multimodal.paths import MODES

from . import (
    audit,
    bridge,
    bridge_data,
    bridge_mix,
    bridge_objective,
    consensus,
    consolidate,
    continual,
    goal_learning,
    narration_train,
    objective,
    spoken,
    spoken_data,
    train,
)
from .download import digest
from .robot_data import ensure

ROOT = audit.ROOT / "integration"


def code():
    return {
        **consolidate.code(),
        **{
            "experiments/multimodal/" + k + ".py": digest(
                Path("experiments/multimodal") / (k + ".py")
            )
            for k in (
                "bridge",
                "bridge_objective",
                "bridge_data",
                "integrate",
                "bridge_mix",
                "narration_train",
                "narration_data",
            )
        },
    }


def extend(parent, paths, temporal):
    """Transfer every original tensor and require exact agreement at insertion."""
    old = parent.config
    ensure(
        old.paths == "none" and not old.temporal and old.refinement == "none", "Unexpected parent"
    )
    if paths == "none" and not temporal:
        return parent
    with torch.random.fork_rng(devices=[]):
        model = FiberJEPA(replace(old, paths=paths, temporal=temporal))
    result = model.load_state_dict(parent.state_dict(), strict=False)
    allowed = tuple("encoder." + k + "." for k in ("paths", "temporal"))
    expect = {k for k in model.state_dict() if k.startswith(allowed)}
    ensure(
        expect and set(result.missing_keys) == expect and not result.unexpected_keys,
        "Partial parent transfer",
    )
    return model


def merge(params, loss, tag, metrics, stats):
    first = continual.save_gradients(params)
    loss.backward()
    ensure(not stats.keys() & metrics.keys(), "Overlapping metric")
    stats.update({k: v.detach() for k, v in metrics.items()})
    stats.update(consolidate.project(params, first, tag))


def step(model, optimizer, prior, images, demos, auxiliary, g, i, spec):
    params = list(model.parameters())
    j = i + 1
    device = g.device
    cast = dict(device_type=device.type, dtype=torch.bfloat16, enabled=spec["precision"] == "bf16")
    seed = spec["seed"] * 10000019 + i
    lr = train.schedule(i, spec["steps"], spec["lr"])
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    ds, old, secondary = prior
    g.manual_seed(336113 + seed)
    with torch.autocast(**cast):
        loss, _ = objective.batch_loss(
            model, ds, spec["batch"], g, secondary=secondary, reciprocal=True
        )
    loss.backward()
    stats = dict(old_loss=loss.detach())
    goal, valid, source, delay = auxiliary
    if source is not None:
        g.manual_seed(589723 + seed)
        inputs = goal_learning.examples(goal, valid, delay, spec["batch"], g)
        with torch.autocast(**cast):
            cost, report = goal_learning.objective_pair(model, *inputs, spec["goals"] != "cue", g)
        merge(params, cost, "goal", report, stats)
    if i % 2 == 0:
        ds, targets, readout = images
        signals, words = consensus.draw(ds, spec["captions"], 883137 + seed, device, targets)
        omit = spoken.MODALITIES[(i // 2) % 3]
        with torch.autocast(**cast):
            cost, report = consensus.loss(model, signals, omit, readout, words)
        merge(params, cost, "caption", report, stats)
        if readout is not None:
            stats["readout_norm"] = torch.nn.utils.clip_grad_norm_(
                readout.parameters(), 1.0, error_if_nonfinite=True
            )
    if demos is not None:
        if isinstance(demos, bridge_mix.Sampler):
            *clips, audio = demos.sample(spec["clips"], 1093207 + seed, device)
        else:
            clips = demos.sample(
                spec["clips"], 1093207 + seed, device, grouped=spec["pairing"] != "plain"
            )
            audio = None
        with torch.autocast(**cast):
            cost, report = bridge_objective.loss(model, *clips, spec["pairing"], audio=audio)
        merge(params, cost, "clip", report, stats)
    stats["final_norm"] = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    values = torch.stack(list(stats.values())).float().tolist()
    ensure(all(math.isfinite(v) for v in values), f"Nonfinite statistic at step {j}")
    probe = j % spec["probe"] == 0 or j in (1, 16, spec["steps"])
    if probe:
        before = torch.cat([p.detach().flatten() for p in params])
    optimizer.step()
    row = dict(
        step=j,
        lr=lr,
        source=old,
        secondary=secondary,
        practice=source,
        distance=delay,
        **dict(zip(stats, values, strict=True)),
    )
    if probe:
        after = torch.cat([p.detach().flatten() for p in params])
        ratio = float((after - before).norm() / before.norm().clamp_min(1e-12))
        ensure(math.isfinite(ratio), "Invalid relative update")
        row["relative_update"] = ratio
    return row


def export(a, model, spec, trace):
    packet = torch.load(a.parent, map_location="cpu", weights_only=True)
    ensure(digest(a.parent) == spec["parent"], "Parent changed")
    packet.update(
        model={k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
        config=asdict(model.config),
        count=sum(p.numel() for p in model.parameters()),
        integration=spec,
    )
    ensure(all(torch.isfinite(t).all() for t in packet["model"].values()), "Nonfinite parameters")
    # Even the no-demonstration control uses this same fixed physical scaling at evaluation.
    packet["normalization"]["bridge"] = bridge.calibration(audit.record(bridge_data.INDEX)).stats
    target = a.output / (a.name + ".pt")
    train.store(target, packet)
    final = load_checkpoint(target)
    ensure(
        final.info["integration"] == spec and final.info["config"] == asdict(model.config),
        "Export mismatch",
    )
    a.logs.mkdir(parents=True, exist_ok=True)
    with (a.logs / (a.name + ".json")).open("x") as f:
        json.dump(
            dict(
                config=spec, checkpoint=final.info["sha256"], count=final.info["count"], trace=trace
            ),
            f,
            allow_nan=False,
            separators=(",", ":"),
        )
        f.write("\n")
    print("Complete", target, final.info["sha256"], flush=True)


def fit(a):
    ensure(
        a.name
        and a.name.replace("_", "").isalnum()
        and 0 < a.lr < 0.01
        and a.seed >= 0
        and a.batch >= goal_learning.OPTIONS
        and a.batch % 4 == 0
        and min(a.clips, a.captions) >= 2
        and a.period == 2
        and min(a.steps, a.report, a.save, a.probe) > 0
        and (a.stop is None or 0 < a.stop <= a.steps),
        "Invalid settings",
    )
    work = a.work / (a.name + ".pt")
    ensure(
        not (a.output / (a.name + ".pt")).exists()
        and not (a.logs / (a.name + ".json")).exists()
        and work.exists() == a.resume,
        "Output or resume conflict",
    )
    device = torch.device(a.device)
    train.setup(device, a.seed)
    if a.precision == "bf16":
        ensure(device.type == "cuda" and torch.cuda.is_bf16_supported(), "CUDA BF16 required")
    pack = load_checkpoint(a.parent, sha256=a.sha256)
    ensure("integration" not in pack.info, "Expected a twelve-source parent")
    model = extend(pack.model, a.paths, a.temporal).train().to(device)
    for module in (model.encoder.sensors.rgb, model.encoder.sensors.audio):
        module.to(memory_format=torch.channels_last)
    sets = continual.replay(a, pack, device)
    valid = (
        {}
        if a.goals == "none"
        else {k: goal_learning.eligible(sets[k]) for k in goal_learning.SOURCES}
    )
    images = spoken.load("train", a.spoken)
    targets = readout = None
    if a.mode != "plain":
        targets = consensus.build(images, a.mode, device)
        readout = consensus.Readout(model.config.latent, targets.words).to(device)
    demos = None if a.pairing == "none" else bridge.load("train", a.bridge)
    if a.pairing in bridge_mix.FOLLOWUP:
        demos = bridge_mix.Sampler(demos, a.pairing)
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
        clips=a.clips,
        pairing=a.pairing,
        paths=a.paths,
        temporal=a.temporal,
        lr=a.lr,
        probe=a.probe,
        steps=a.steps,
        precision=a.precision,
        spoken=digest(spoken_data.INDEX),
        bridge=digest(bridge_data.INDEX),
        code=code(),
        targets=targets.info if targets is not None else None,
        auxiliary=sum(p.numel() for p in readout.parameters()) if readout is not None else 0,
        eligible={k: len(v) for k, v in valid.items()},
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    )
    if a.pairing in bridge_mix.NARRATED:
        spec["narration"] = digest(narration_train.INDEX)
    history = []
    if a.resume:
        loaded = torch.load(work, map_location="cpu", weights_only=True)
        ensure(loaded["config"] == spec, "Resume settings changed")
        all_weights.load_state_dict(loaded["model"])
        optimizer.load_state_dict(loaded["optimizer"])
        history = loaded["trace"]
        ensure(0 < len(history) == loaded["steps"] <= a.steps, "Truncated recovery")
        del loaded
    old = train.order(a.seed + 421541, a.steps, list(sets))
    goals = consolidate.goal_at(spec)
    g = torch.Generator(device=device)
    start = len(history)
    print(a.name, spec["parent"], spec["pairing"], spec["eligible"], flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    begin = time.perf_counter()
    for i in range(start, a.steps):
        prev, second = old[i]
        source, delay = goals[i]
        history.append(
            step(
                model,
                optimizer,
                (sets[prev], prev, second),
                (images, targets, readout),
                demos,
                (sets.get(source), valid.get(source), source, delay),
                g,
                i,
                spec,
            )
        )
        j = i + 1
        if j % a.report == 0 or j in (1, 16, a.steps):
            recent = history[max(start, j - a.report) :]
            keys = (
                "old_loss",
                "motion_text",
                "text_image",
                "guided_error",
                "audio_to_text",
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
    export(a, model, spec, history)


def parser():
    p = consolidate.parser()
    p.description = __doc__
    p.set_defaults(mode="plain", logs=ROOT)
    p.add_argument("--pairing", choices=bridge_objective.MODES, default="future")
    p.add_argument("--paths", choices=MODES, default="none")
    p.add_argument("--temporal", action="store_true")
    p.add_argument("--bridge", type=Path, default=bridge_data.ROOT)
    p.add_argument("--clips", type=int, default=64)
    return p


if __name__ == "__main__":
    fit(parser().parse_args())
