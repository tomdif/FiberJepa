"""Continual training for Spectrum-JEPA v2 (zero-staleness, 8x8 visual pyramid + multi-slot)."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import torch

from fiber.multimodal import load_checkpoint
from fiberjepa import spectrum

from . import continual, objective, spectrum_loss, spoken, spoken_data, train
from .download import digest
from .robot_data import ensure


def _make_optimizer(model, device, lr: float, spec_mult: float):
    base_decay, base_no, head_decay, head_no = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = name.startswith("spectrum.")
        is_decay = p.ndim >= 2 and not name.endswith(".bias")
        if is_head:
            (head_decay if is_decay else head_no).append(p)
        else:
            (base_decay if is_decay else base_no).append(p)
    groups = [
        {"params": base_decay, "weight_decay": 0.01, "lr": lr, "mult": 1.0},
        {"params": base_no, "weight_decay": 0.0, "lr": lr, "mult": 1.0},
        {"params": head_decay, "weight_decay": 0.01, "lr": lr * spec_mult, "mult": spec_mult},
        {"params": head_no, "weight_decay": 0.0, "lr": lr * spec_mult, "mult": spec_mult},
    ]
    kwargs = {"fused": True} if device.type == "cuda" else {}
    return torch.optim.AdamW([g for g in groups if g["params"]], betas=(0.9, 0.95), **kwargs)


def step(model, opt, images, prior, g, i, spec):
    device = g.device
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("spectrum.")]
    spec_params = list(model.spectrum.parameters())
    params = backbone_params + spec_params
    rate = train.schedule(i, spec["steps"], spec["lr"])
    for group in opt.param_groups:
        group["lr"] = rate * group["mult"]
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
    old = continual.save_gradients(backbone_params)
    batch = spectrum_loss.sample(images, spec["captions"], seed + 176569, device, spec["rule"])
    with torch.autocast(**context):
        caption, info = spectrum_loss.caption(model, batch, spoken.MODALITIES[i % 3], spec["rule"])
    caption.backward()
    metrics.update({k: v.detach() for k, v in info.items()})
    # Project & normalize backbone gradients independently so Spectrum never steals backbone norm!
    metrics.update(continual.install(backbone_params, old, project=True))
    spec_norm = torch.nn.utils.clip_grad_norm_(spec_params, 1.0, error_if_nonfinite=True)
    metrics["spec_norm"] = spec_norm.detach()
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
    ensure(a.mode == "projected" and a.rule in spectrum_loss.RULES, "Expected paired rehearsal")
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
    slots, dim, fine_rgb, _, _, _, _ = spectrum_loss.RULES[a.rule]
    spec = dict(
        parent=bundle.info["sha256"],
        mode=a.mode,
        rule=a.rule,
        slots=slots,
        scene_dim=dim,
        fine_rgb=fine_rgb,
        spec_lr_mult=a.spec_lr_mult,
        loss_code=digest(Path(spectrum_loss.__file__)),
        metric=digest(Path(spectrum.__file__)),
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
    model = spectrum.add(bundle.model, slots=slots, dim=dim, fine_rgb=fine_rgb).train()
    print(
        a.name,
        "params",
        sum(p.numel() for p in model.parameters()),
        spec["parent"][:12],
        code[:12],
        flush=True,
    )
    if a.require_code:
        ensure(a.require_code == code, "Unexpected training sources")
    for conv in (model.encoder.sensors.rgb, model.encoder.sensors.audio):
        conv.to(memory_format=torch.channels_last)
    opt = _make_optimizer(model, device, a.lr, a.spec_lr_mult)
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
            avg = lambda k: sum(x[k] for x in recent) / len(recent)  # noqa: E731
            cost = (time.perf_counter() - start) / (j - base)
            peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0
            print(
                f"step {j} loss {avg('loss'):.3f} a2t {avg('audio_to_text'):.3f} "
                f"t2r {avg('text_to_rgb'):.3f} r2t {avg('rgb_to_text'):.3f} "
                f"ssl {avg('rgb_ssl'):.3f} er_sc {avg('erank_sc'):.1f} er_ex {avg('erank_ex'):.1f} "
                f"cnorm {avg('caption_norm'):.1f} s/step {cost:.3f} GiB {peak:.2f}",
                flush=True,
            )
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
    state.update(**spectrum.state(model), continuation=spec)
    ensure(all(torch.isfinite(x).all() for x in state["model"].values()), "Nonfinite checkpoint")
    train.store(target, state)
    check = spectrum.load(target)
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
    p.set_defaults(log=Path("results/multimodal/spectrum_fit"))
    p.add_argument("--rule", choices=tuple(spectrum_loss.RULES), required=True)
    p.add_argument("--spec-lr-mult", type=float, default=3.0)
    p.add_argument("--require-code")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
