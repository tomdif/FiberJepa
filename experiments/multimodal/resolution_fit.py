"""Matched continuation for shared-scene and exact-utterance objectives."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import torch

from fiber.multimodal import load_checkpoint
from fiberjepa import resolution

from . import continual, objective, resolution_loss, spoken, spoken_data, train
from .download import digest
from .robot_data import ensure


def step(model, opt, images, prior, g, i, spec):
    device = g.device
    params = list(model.parameters())
    rate = train.schedule(i, spec["steps"], spec["lr"])
    for group in opt.param_groups:
        group["lr"] = rate
    context = dict(
        device_type=device.type, dtype=torch.bfloat16, enabled=spec["precision"] == "bf16"
    )
    opt.zero_grad(set_to_none=True)
    seed = spec["seed"] * 10000019 + i
    ds, secondary = prior
    g.manual_seed(seed + 4341001)
    with torch.autocast(**context):
        loss, stats = objective.batch_loss(
            model, ds, spec["batch"], g, secondary=secondary, reciprocal=True
        )
    loss.backward()
    metrics = {"old_" + k: v.detach() for k, v in stats.items()}
    old = continual.save_gradients(params)
    signals = resolution_loss.sample(images, spec["captions"], seed + 176569, device, spec["rule"])
    with torch.autocast(**context):
        caption, info = resolution_loss.caption(
            model, signals, spoken.MODALITIES[i % 3], spec["rule"]
        )
    caption.backward()
    metrics.update({k: v.detach() for k, v in info.items()})
    metrics.update(continual.install(params, old, project=True))
    vals = torch.stack(list(metrics.values())).float().tolist()
    ensure(all(math.isfinite(v) for v in vals), f"Nonfinite objective at step {i + 1}")
    probe = (i + 1) % spec["probe"] == 0 or i + 1 in (1, 16, spec["steps"])
    if probe:
        before = torch.cat([p.detach().flatten() for p in params])
    opt.step()
    result = dict(
        step=i + 1,
        lr=rate,
        source=ds.name,
        secondary=bool(secondary),
        **dict(zip(metrics, vals, strict=True)),
    )
    if probe:
        after = torch.cat([p.detach().flatten() for p in params])
        ratio = float((after - before).norm() / before.norm().clamp_min(1e-12))
        ensure(math.isfinite(ratio), "Nonfinite parameter update")
        result["relative_update"] = ratio
    return result


def run(a):
    ensure(a.mode == "projected" and a.rule in resolution_loss.RULES, "Expected paired rehearsal")
    ensure(a.name.replace("_", "").isalnum() and a.seed >= 0, "Run ID")
    ensure(
        min(a.captions, a.steps, a.batch, a.save, a.report, a.probe) > 0
        and a.batch % 4 == 0
        and 0 < a.lr < 0.01,
        "Training plan",
    )
    target = a.output / (a.name + ".pt")
    log = a.log / (a.name + ".json")
    progress = a.work / (a.name + ".pt")
    ensure(
        not target.exists() and not log.exists() and progress.exists() == a.resume,
        "Unexpected paths",
    )
    device = torch.device(a.device)
    train.setup(device, a.seed)
    if a.precision == "bf16":
        ensure(device.type == "cuda" and torch.cuda.is_bf16_supported(), "Need CUDA BF16")
    bundle = load_checkpoint(a.parent, device=device, sha256=a.sha256)
    ensure(
        "continuation" not in bundle.info and bundle.model.refiner is None,
        "Expected unmodified parent",
    )
    sets = continual.replay(a, bundle, device)
    images = spoken.load("train", a.spoken)
    spec = dict(
        parent=bundle.info["sha256"],
        mode=a.mode,
        rule=a.rule,
        loss_code=digest(resolution_loss.__file__),
        metric=digest(resolution.__file__),
        seed=a.seed,
        batch=a.batch,
        captions=a.captions,
        lr=a.lr,
        steps=a.steps,
        probe=a.probe,
        precision=a.precision,
        torch=str(torch.__version__),
        source=digest(spoken_data.INDEX),
        code=continual.code(),
        trainer=digest(Path(__file__)),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    )
    code = hashlib.sha256(json.dumps(spec["code"], sort_keys=True).encode()).hexdigest()
    print(a.name, spec["parent"], code, spec["trainer"], flush=True)
    if a.require_code:
        ensure(a.require_code == code, "Unexpected training sources")
    model = resolution.add(bundle.model).train()
    for conv in (model.encoder.sensors.rgb, model.encoder.sensors.audio):
        conv.to(memory_format=torch.channels_last)
    opt = continual.optimize(model, device)
    trace = []
    if a.resume:
        state = torch.load(progress, map_location="cpu", weights_only=True)
        ensure(state["spec"] == spec, "Different run")
        trace = state["trace"]
        ensure(len(trace) == state["steps"] <= a.steps, "Incomplete progress")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        del state
    plan = train.order(a.seed + 30017, a.steps, list(sets))
    generator = torch.Generator(device=device)
    base = len(trace)
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for i in range(base, a.steps):
        ds, secondary = plan[i]
        trace.append(step(model, opt, images, (sets[ds], secondary), generator, i, spec))
        j = i + 1
        if j % a.report == 0 or j in (1, 16, a.steps):
            recent = trace[max(base, j - a.report) :]
            avg = sum(x["loss"] for x in recent) / len(recent)
            cost = (time.perf_counter() - start) / (j - base)
            peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0
            print(f"step {j} loss {avg:.5f} sec/step {cost:.4f} peak_GiB {peak:.3f}", flush=True)
        if j % a.save == 0 or j == a.stop:
            train.store(
                progress,
                dict(
                    spec=spec,
                    trace=trace,
                    steps=j,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                ),
            )
        if j == a.stop and j < a.steps:
            return
    state = torch.load(a.parent, map_location="cpu", weights_only=True)
    ensure(digest(a.parent) == spec["parent"], "Parent changed")
    state.update(
        **resolution.state(model),
        continuation=spec,
    )
    ensure(all(torch.isfinite(x).all() for x in state["model"].values()), "Nonfinite checkpoint")
    train.store(target, state)
    check = resolution.load(target)
    ensure(
        check.calibration == bundle.calibration and check.info["continuation"] == spec,
        "Failed reload",
    )
    result = dict(
        checkpoint=check.info["sha256"], count=check.info["count"], continuation=spec, trace=trace
    )
    log.parent.mkdir(exist_ok=True, parents=True)
    with log.open("x") as f:
        f.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("Complete", target, result["checkpoint"], flush=True)


def parser():
    p = continual.parser()
    p.description = __doc__
    p.set_defaults(log=Path("results/multimodal/resolution_fit"))
    p.add_argument("--rule", choices=resolution_loss.RULES, required=True)
    p.add_argument("--require-code")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
