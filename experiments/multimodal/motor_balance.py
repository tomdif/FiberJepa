"""Mix all seven actuator schemas on each step while keeping one set of weights."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from fiberjepa import motor

from . import motor_data as bank
from . import motor_fit as fit
from . import train
from .download import digest
from .robot_data import ensure


def code():
    k = Path(__file__).relative_to(Path.cwd())
    return {**fit.code(), str(k): digest(k)}


def loss(model, part, scale, group):
    # Equal weight per row regardless of channel count. In the control, shuffle
    # the target within each source, so similar magnitudes are still expected.
    result = model(part.obs, part.plan)
    step_error = (result.change - part.change) / scale
    penalty = F.smooth_l1_loss(step_error, torch.zeros_like(step_error), beta=0.1, reduction="none")
    valid = part.obs.visible.float()
    per = (penalty.mean(1) * valid).sum(-1) / valid.sum(-1).clamp_min(1.0)
    target = part.target
    if model.mode == "shuffled":
        target = target.unflatten(0, (-1, group)).roll(group // 2, 1).flatten(0, 1)
    latent = 1 - (result.target * target).sum(-1)
    coeff = 0.0 if model.mode in ("numeric", "physical") else 0.05
    summ = torch.stack([per, latent], 1).view(-1, group, 2).mean(1)
    return per.mean() + coeff * latent.mean(), summ.detach()


def train_run(args, mode, device, data, scale, valid):
    seed = args.seed
    tag = f"{args.prefix}_{mode}_s{seed}"
    path, log = fit.OUT / (tag + ".pt"), fit.LOG / (tag + ".json")
    ensure(not path.exists() and not log.exists(), "Existing model")
    train.setup(device, seed)
    model = motor.Motor(mode=mode).to(device)
    config = dict(
        mode=mode,
        steps=args.steps,
        seed=seed,
        group=args.group,
        lr=args.lr,
        parent=bank.PARENT,
        count=sum(p.numel() for p in model.parameters()),
        samples={k: digest(bank.path(k, "train")) for k in bank.SOURCES},
        scale=scale.tolist(),
        inputs={k: bank.spec(k, "train")["inputs"] for k in bank.SOURCES},
        code=code(),
        torch=str(torch.__version__),
        precision="TF32" if device.type == "cuda" else "FP32",
    )
    g = torch.Generator(device=device).manual_seed(773267 + seed)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.01, fused=device.type == "cuda"
    )
    trace = []
    now = time.monotonic()
    n = len(bank.SOURCES)
    each = bank.SIZES["train"]
    ensure(len(data.plan) == n * each, "Unbalanced")
    offsets = torch.arange(n, device=device).unsqueeze(-1) * each
    std = scale.repeat_interleave(args.group, dim=0)
    for i in range(args.steps):
        opt.param_groups[0]["lr"] = train.schedule(i, args.steps, args.lr)
        opt.zero_grad(set_to_none=True)
        ix = torch.randint(each, (n, args.group), device=device, generator=g)
        value, stats = loss(model, bank.select(data, (ix + offsets).flatten()), std, args.group)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        trace.append(torch.cat((stats.flatten(), norm.view(1))))
        if i == 0 or (i + 1) % args.report == 0 or i + 1 == args.steps:
            avg = torch.stack(trace[-args.report :]).mean(0)
            ensure(torch.isfinite(avg).all(), "Nonfinite training")
            print(
                tag,
                i + 1,
                *(round(float(v), 4) for v in avg[:-1:2]),
                round(float(avg[-1]), 4),
                round(time.monotonic() - now, 1),
                flush=True,
            )
    weights = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    report = torch.stack(trace).cpu()
    ensure(
        torch.isfinite(report).all() and all(torch.isfinite(v).all() for v in weights.values()),
        "Nonfinite export",
    )
    train.store(path, dict(config=config, weights=weights))
    log.parent.mkdir(exist_ok=True, parents=True)
    cols = [f"{k}_{kind}" for k in bank.SOURCES for kind in ("physical", "latent")] + ["preclip"]
    with log.open("x") as file:
        json.dump(
            dict(config=config, sha256=digest(path), trace=report.tolist(), columns=cols),
            file,
            allow_nan=False,
            separators=(",", ":"),
        )
        file.write("\n")
    if valid:
        print(tag, fit.preview(model.eval(), valid), flush=True)


def main(a):
    ensure(
        a.seed >= 0
        and a.steps > 32
        and a.group >= 2
        and a.group % 2 == 0
        and 0 < a.lr < 0.01
        and a.report > 0,
        "Inputs",
    )
    device = torch.device(a.device)
    train.setup(device, a.seed)
    batches = [bank.load(k, "train", device) for k in bank.SOURCES]
    valid = {k: bank.load(k, "dev", device) for k in bank.SOURCES} if a.preview else {}
    scale = torch.stack([fit.scales(r) for r in batches])
    data = bank.cat(batches)
    del batches
    for mode in a.modes:
        train_run(a, mode, device, data, scale, valid)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--prefix", default="response")
    p.add_argument("--steps", type=int, default=24576)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--group", type=int, default=96)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--report", type=int, default=1024)
    p.add_argument("--modes", choices=motor.MODES, nargs="+", default=["joint"])
    p.add_argument("--preview", action="store_true")
    main(p.parse_args())
