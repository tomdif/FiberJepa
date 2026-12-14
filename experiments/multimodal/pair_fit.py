"""Continue a shared predictor with paired descriptions and the same physical rehearsal."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import torch

from fiber.multimodal import load_checkpoint
from fiber.multimodal.training import pairs

from . import caption_pairs, continual, objective, spoken, spoken_data, train
from .download import digest
from .robot_data import ensure

STEPS = 3120
LR = 0.0001
SEED = 1101
LOG = Path("results/multimodal/pairs")


def code():
    paths = [Path("experiments/multimodal") / f"{k}.py" for k in ("caption_pairs", "pair_fit")]
    paths.append(Path("fiber/multimodal/training/pairs.py"))
    ensure(pairs.__name__.endswith(".pairs"), "Missing pair transform")
    return {**continual.code(), **{str(p): digest(p) for p in paths}}


def update(model, opt, corpus, prior, g, i, spec):
    ds, secondary = prior
    params = list(model.parameters())
    lr = train.schedule(i, spec["steps"], spec["lr"])
    for block in opt.param_groups:
        block["lr"] = lr
    context = dict(
        device_type=g.device.type, enabled=spec["precision"] == "bf16", dtype=torch.bfloat16
    )
    opt.zero_grad(set_to_none=True)
    seed = spec["seed"] * 10000019 + i
    g.manual_seed(seed + 4341001)
    with torch.autocast(**context):
        old, _ = objective.batch_loss(
            model, ds, spec["batch"], g, secondary=secondary, reciprocal=True
        )
    old.backward()
    initial = continual.save_gradients(params)
    signals, indices = caption_pairs.sample(
        corpus, spec["pairing"], spec["captions"], seed + 176569, g.device
    )
    with torch.autocast(**context):
        loss, details = caption_pairs.batch(
            model, signals, spoken.MODALITIES[i % 3], spec["pairing"]
        )
    loss.backward()
    details.update(old_loss=old, **continual.install(params, initial, project=True))
    logged = torch.stack([x.detach() for x in details.values()]).float().tolist()
    ensure(all(math.isfinite(v) for v in logged), "Nonfinite objective")
    j = i + 1
    probe = j % spec["probe"] == 0 or j in (1, 16, spec["steps"])
    if probe:
        before = torch.cat([p.detach().flatten() for p in params])
    opt.step()
    result = dict(
        step=j,
        lr=lr,
        source=ds.name,
        secondary=bool(secondary),
        rows=hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest(),
        **dict(zip(details, logged, strict=True)),
    )
    if probe:
        after = torch.cat([p.detach().flatten() for p in params])
        ratio = float((after - before).norm() / before.norm().clamp_min(1e-12))
        ensure(math.isfinite(ratio), "Nonfinite update")
        result["relative_update"] = ratio
    return result


def run(a):
    ensure(
        a.mode == "projected" and a.name.replace("_", "").isalnum() and a.seed >= 0 and a.sha256,
        "Expected fixed parent and projected gradient",
    )
    ensure(
        min(a.report, a.probe, a.save, a.steps, a.batch) > 0
        and a.batch % 4 == 0
        and a.captions >= 4
        and a.captions % 2 == 0
        and 0 < a.lr < 0.01,
        "Batch or rate",
    )
    ensure(a.stop is None or 0 < a.stop <= a.steps, "Stop count")
    target = a.output / (a.name + ".pt")
    log = a.log / (a.name + ".json")
    progress = a.work / (a.name + ".pt")
    ensure(
        not target.exists() and not log.exists() and progress.exists() == a.resume,
        "Output or resume conflict",
    )
    device = torch.device(a.device)
    train.setup(device, a.seed)
    if a.precision == "bf16":
        ensure(device.type == "cuda" and torch.cuda.is_bf16_supported(), "Need CUDA BF16")
    bundle = load_checkpoint(a.parent, device=device, sha256=a.sha256)
    ensure(
        "continuation" in bundle.info
        and "pairs" not in bundle.info
        and bundle.model.refiner is None,
        "Expected caption model",
    )
    model = bundle.model.train()
    for conv in (model.encoder.sensors.rgb, model.encoder.sensors.audio):
        conv.to(memory_format=torch.channels_last)
    spec = dict(
        parent=bundle.info["sha256"],
        pairing=a.pairing,
        steps=a.steps,
        lr=a.lr,
        batch=a.batch,
        captions=a.captions,
        precision=a.precision,
        probe=a.probe,
        seed=a.seed,
        torch=str(torch.__version__),
        source=digest(spoken_data.INDEX),
        code=code(),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    )
    sha = hashlib.sha256(json.dumps(spec["code"], sort_keys=True).encode()).hexdigest()
    print(a.name, spec["parent"], sha, flush=True)
    if a.require_code:
        ensure(sha == a.require_code, "Changed code")
    sets = continual.replay(a, bundle, device)
    corpus = spoken.load("train", a.spoken)
    plan = train.order(a.seed + 30017, a.steps, list(sets))
    opt = continual.optimize(model, device)
    trace = []
    if a.resume:
        snap = torch.load(progress, map_location="cpu", weights_only=True)
        trace = snap["trace"]
        ensure(
            snap["spec"] == spec and 0 < len(trace) == snap["steps"] <= a.steps,
            "Incompatible resume",
        )
        model.load_state_dict(snap["model"])
        opt.load_state_dict(snap["optimizer"])
        del snap
    g = torch.Generator(device=device)
    base = len(trace)
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for i in range(base, a.steps):
        key, secondary = plan[i]
        trace.append(update(model, opt, corpus, (sets[key], secondary), g, i, spec))
        j = i + 1
        if j % a.report == 0 or j in (1, 16, a.steps):
            recent = trace[max(base, j - a.report) :]
            stats = {
                k: round(sum(r[k] for r in recent) / len(recent), 5)
                for k in ("loss", "audio_to_rgb", "center_hit", "deviation_hit")
                if k in recent[-1]
            }
            peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            print(
                "step",
                j,
                stats,
                "s/step",
                round((time.perf_counter() - start) / (j - base), 4),
                "peak_GiB",
                round(peak, 3),
                flush=True,
            )
        if j % a.save == 0 or j == a.stop:
            train.store(
                progress,
                dict(
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    spec=spec,
                    trace=trace,
                    steps=j,
                ),
            )
        if j == a.stop and j < a.steps:
            return
    parent = torch.load(a.parent, weights_only=True, map_location="cpu")
    ensure(digest(a.parent) == spec["parent"], "Parent changed")
    parent.update(
        model={k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, pairs=spec
    )
    ensure(all(torch.isfinite(t).all() for t in parent["model"].values()), "Nonfinite checkpoint")
    train.store(target, parent)
    check = load_checkpoint(target)
    ensure(check.calibration == bundle.calibration and check.info["pairs"] == spec, "Reload")
    record = dict(
        checkpoint=check.info["sha256"], config=spec, count=check.info["count"], trace=trace
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x") as f:
        f.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    print("Complete", target, record["checkpoint"], flush=True)


def parser():
    p = continual.parser()
    p.description = __doc__
    p.set_defaults(seed=SEED, steps=STEPS, lr=LR, log=LOG, report=260, save=1040)
    p.add_argument("--pairing", choices=caption_pairs.MODES, required=True)
    p.add_argument("--require-code")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
