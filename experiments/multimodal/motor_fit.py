"""Train one small shared motor extension. The parent remains unchanged."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiberjepa import motor

from . import motor_data as bank
from . import train
from .download import digest
from .robot_data import ensure

OUT = Path("models/multimodal")
LOG = Path("results/multimodal/motor_fit")


def schedule(seed, steps):
    g = np.random.default_rng([112905, seed])
    sources = bank.SOURCES
    return np.concatenate(
        [g.permutation(sources) for _ in range((steps + len(sources) - 1) // len(sources))]
    )[:steps].tolist()


def scales(data):
    return data.change.square().mean(0).sqrt().clamp(0.02, 2.0)


def losses(model, data, scale):
    # All supervision paths terminate in the loss.
    y, z = model(data.obs, data.plan)
    mask = data.obs.visible[:, None].float()
    err = (y - data.change) / scale
    val = (
        F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.2, reduction="none") * mask
    ).sum() / (mask.sum() * bank.H)
    target = data.target
    if model.mode == "shuffled":
        target = target.roll(len(z) // 2, 0)
    latent = 1.0 - (z * target).sum(-1).mean()
    coeff = 0 if model.mode in ("physical", "numeric") else 0.05
    return val + coeff * latent, torch.stack((val.detach(), latent.detach()))


def code():
    return {
        str(k): digest(k)
        for k in [
            Path(motor.__file__).relative_to(Path.cwd()),
            Path(bank.__file__).relative_to(Path.cwd()),
            Path(__file__).relative_to(Path.cwd()),
        ]
    }


@torch.inference_mode()
def preview(model, sets):
    out = {}
    for name, v in sets.items():
        y = torch.cat(
            [
                model(batch.obs, batch.plan).change
                for chunk in torch.arange(len(v.row), device=v.row.device).split(512)
                for batch in [bank.select(v, chunk)]
            ]
        )
        truth = v.change[:, -1]

        def mean(a):
            r = (a - truth).square() * v.obs.visible
            return float((r.sum() / v.obs.visible.sum()).sqrt())

        out[name] = [round(mean(a), 5) for a in (v.reference, y[:, -1])]
        if name == "cube":
            calibration = bank.load_checkpoint(bank.FILE, sha256=bank.PARENT).calibration[name]
            std = y.new_tensor(calibration.stats["state"][1][:3])
            out["wrist_mm"] = [
                round(float(((a - truth)[:, :3] * std).norm(dim=1).mean() * 1000), 5)
                for a in (v.reference, y[:, -1])
            ]
    return out


def run(a):
    device = torch.device(a.device)
    train.setup(device, a.seed)
    ensure(
        a.steps > 0
        and a.steps % len(bank.SOURCES) == 0
        and a.batch >= 2
        and a.seed >= 0
        and 0 < a.lr < 0.01,
        "Inputs",
    )
    sets = {name: bank.load(name, "train", device) for name in bank.SOURCES}
    scale = {k: scales(v) for k, v in sets.items()}
    program = schedule(a.seed, a.steps)
    valid = {name: bank.load(name, "dev", device) for name in bank.SOURCES} if a.preview else {}
    for mode in a.modes:
        tag = f"{a.prefix}_{mode}_s{a.seed}"
        dest = OUT / (tag + ".pt")
        log = LOG / (tag + ".json")
        ensure(not dest.exists() and not log.exists(), "Already trained")
        train.setup(device, a.seed)
        model = motor.Motor(mode=mode).to(device)
        config = dict(
            mode=mode,
            steps=a.steps,
            seed=a.seed,
            batch=a.batch,
            lr=a.lr,
            parent=bank.PARENT,
            count=sum(p.numel() for p in model.parameters()),
            samples={k: digest(bank.path(k, "train")) for k in sets},
            scale={k: v.tolist() for k, v in scale.items()},
            sources={k: bank.spec(k, "train")["inputs"] for k in sets},
            code=code(),
            torch=str(torch.__version__),
            precision="TF32" if device.type == "cuda" else "FP32",
        )
        g = torch.Generator(device=device).manual_seed(39943 + a.seed)
        opt = torch.optim.AdamW(
            model.parameters(), lr=a.lr, weight_decay=0.01, fused=device.type == "cuda"
        )
        trace = []
        now = time.monotonic()
        for i, name in enumerate(program):
            lr = train.schedule(i, a.steps, a.lr)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            data = sets[name]
            ids = torch.randint(len(data.row), (a.batch,), device=device, generator=g)
            loss, stats = losses(model, bank.select(data, ids), scale[name])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            trace.append(torch.cat((stats, norm.view(1))))
            if i == 0 or (i + 1) % a.report == 0 or i + 1 == a.steps:
                avg = torch.stack(trace[-a.report :]).mean(0)
                ensure(torch.isfinite(avg).all(), "Nonfinite training")
                print(
                    tag,
                    i + 1,
                    *(round(float(v), 6) for v in avg),
                    round(time.monotonic() - now, 1),
                    flush=True,
                )
        result = torch.stack(trace).cpu()
        weights = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        ensure(
            torch.isfinite(result).all() and all(torch.isfinite(v).all() for v in weights.values()),
            "Invalid export",
        )
        train.store(dest, dict(config=config, weights=weights))
        LOG.mkdir(exist_ok=True, parents=True)
        with log.open("x") as fh:
            json.dump(
                dict(
                    config=config,
                    sha256=digest(dest),
                    trace=result.tolist(),
                    columns=["physical", "latent", "preclip"],
                ),
                fh,
                separators=(",", ":"),
                allow_nan=False,
            )
            fh.write("\n")
        if valid:
            print(tag, preview(model.eval(), valid), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--prefix", default="transport")
    p.add_argument("--steps", type=int, default=28000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--report", type=int, default=1000)
    p.add_argument("--modes", choices=motor.MODES, nargs="+", default=["joint"])
    p.add_argument("--preview", action="store_true")
    run(p.parse_args())
