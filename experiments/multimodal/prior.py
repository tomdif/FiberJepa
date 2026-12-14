"""Train a single-coordinate dynamical prior on generated time series."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from fiber.multimodal.dynamics import STEPS, ScalarDynamics

from . import processes, train
from .download import digest
from .robot_data import ensure

FILES = (
    "fiber/multimodal/dynamics.py",
    "experiments/multimodal/processes.py",
    "experiments/multimodal/prior.py",
    "experiments/multimodal/train.py",
)
NAME = "scalar_dynamics"
SETTINGS = dict(steps=8192, batch=1024, lr=0.001, seed=8251)


def draw_loss(model, n, g, steps):
    x, valid, t, y = processes.sample(n, g)
    pred, scale = model(x, valid, t, steps)
    # Surprises following an almost constant history would dominate squared loss.
    target = ((y - x[:, -1:]) / scale.clamp_min(1e-6)).clamp(-12, 12)
    valid = scale > 1e-6
    loss = F.smooth_l1_loss(pred, target, beta=0.7, reduction="none")
    cost = (loss * valid).sum() / (valid.sum() * len(STEPS)).clamp_min(1)
    return (
        cost,
        ((pred * scale + x[:, -1:] - y).square().mean(0)).detach(),
        ((x[:, -1:] - y).square().mean(0)).detach(),
    )


def fit(device, output, logs, name=NAME, *, steps, batch, lr, seed):
    train.setup(device, seed)
    path = output / (name + ".pt")
    log = logs / (name + ".json")
    ensure(not path.exists() and not log.exists(), "Prior already exists")
    clock = torch.tensor(STEPS, device=device)
    model = ScalarDynamics().to(device)
    generator = torch.Generator(device=device).manual_seed(47691 + seed)
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01, fused=device.type == "cuda"
    )
    spec = dict(
        steps=steps,
        batch=batch,
        seed=seed,
        lr=lr,
        sources={p: digest(p) for p in FILES},
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        torch=str(torch.__version__),
    )
    trace = []
    start = time.perf_counter()
    for i in range(steps):
        rate = train.schedule(i, steps, lr)
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        loss, error, persist = draw_loss(model, batch, generator, clock)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        probe = (i + 1) % 64 == 0 or i + 1 in (1, 16, steps)
        if probe:
            before = torch.cat([p.detach().flatten() for p in model.parameters()])
        opt.step()
        metrics = torch.cat((torch.stack((loss.detach(), norm)), error, persist)).tolist()
        ensure(all(math.isfinite(x) for x in metrics), "Nonfinite prior measurement")
        row = dict(
            step=i + 1,
            lr=rate,
            loss=metrics[0],
            gradient=metrics[1],
            mse=metrics[2:5],
            repeat=metrics[5:],
        )
        if probe:
            after = torch.cat([p.detach().flatten() for p in model.parameters()])
            row["relative_update"] = float((after - before).norm() / before.norm().clamp_min(1e-6))
        trace.append(row)
        if (i + 1) % 512 == 0 or i + 1 in (1, 16, steps):
            print(
                "step",
                i + 1,
                "loss",
                round(row["loss"], 6),
                "error",
                round(metrics[4], 4),
                "hold",
                round(metrics[7], 4),
                "seconds",
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    ensure(all(torch.isfinite(v).all() for v in state.values()), "Nonfinite weights")
    train.store(path, dict(config=spec, model=state))
    logs.mkdir(exist_ok=True, parents=True)
    with log.open("x") as handle:
        json.dump(
            dict(
                config=spec,
                count=sum(v.numel() for v in state.values()),
                checkpoint=digest(path),
                trace=trace,
            ),
            handle,
            separators=(",", ":"),
            allow_nan=False,
        )
        handle.write("\n")
    print("Complete", path, digest(path), flush=True)


def load(path, sha256):
    ensure(digest(path) == sha256, "Different scalar prior")
    packet = torch.load(path, weights_only=True, map_location="cpu")
    ensure(all(packet["config"][k] == v for k, v in SETTINGS.items()), "Different prior settings")
    model = ScalarDynamics()
    model.load_state_dict(packet["model"], strict=True)
    return model.requires_grad_(False).eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path, default=Path("models/multimodal"))
    p.add_argument("--logs", type=Path, default=Path("results/multimodal/prior"))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.smoke:
        fit(
            torch.device(a.device),
            a.output,
            a.logs,
            name="check_prior",
            **dict(SETTINGS, steps=24, batch=64),
        )
    else:
        fit(torch.device(a.device), a.output, a.logs, **SETTINGS)
