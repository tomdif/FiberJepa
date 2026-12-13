"""Fit matched heads for observed, alternative path pairs on the training split."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.slip.probe import residual
from experiments.transfer.records import require, sha

from .cache import BASE, DEST, TEACHER
from .data import FIELDS, load
from .model import ARMS, CODE, Contrast, access

OUT = Path("models/counter")
FITS = (0, 42, 3072)
BATCH = 2048
STEPS = 10000
COLUMNS = ("loss", "pose", "embedding", "impulse", "gate")


def objective(model, arm, data, row, i, j):
    paired, joint, force = ARMS[arm]
    x = access(data, row, i, j)
    y, z, contact, w = model(x, paired)
    # Witness images, future visual tokens and sector labels are distinct.
    # Use the *alternative* tokens and field only on this side of the loss.
    truth = data["observed"][row, j]
    goal = data["encoded"][row, j, :CODE].float()
    d = y - truth

    def length(v):
        return (v.square().sum(-1) + 0.1**2).sqrt()

    # Normalize error scale across short approaches and prolonged contact.
    scale = 1 + 0.32 * x["length"].flatten()
    pose = ((length(d[:, :2]) * 0.23 + length(d[:, 2:4]) + length(d[:, 4:6] * 24.5)) / scale).mean()
    if paired:
        anchor = x["actual"][:, :CODE]
        # The same origin on both sides makes the target a difference.
        z = z - anchor
        goal = goal - anchor
    embed = F.smooth_l1_loss(z, goal, beta=0.12)
    impulse = pose.new_zeros(())
    if force != "none":
        impulse = F.smooth_l1_loss(contact, data[force][row, j], beta=0.12)
    total = pose + (6 * embed if joint else 0.0) + 5 * impulse
    return total, torch.stack([total, pose, embed, impulse, w.mean()]).detach()


@torch.no_grad()
def quick(model, arm, dev, index):
    row, i, j = index
    y, *_ = model(access(dev, row, i, j), ARMS[arm][0])
    return residual(y, dev["observed"][row, j]).mean(0).tolist()


def fit(arm, seed, data, valid, dev, dest, steps, device):
    torch.manual_seed(seed)
    model = Contrast().to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=1.5e-3, weight_decay=1.0e-4, fused=device.startswith("cuda")
    )
    # Sample from exactly the same ordered pairs in each case.
    prng = torch.Generator(device=device).manual_seed(seed + 478212)
    held = dev["valid"].nonzero(as_tuple=True)
    probe = torch.randint(0, len(held[0]), (32768,), device=device, generator=prng)
    index = tuple(col[probe] for col in held)
    logs = []
    sums = torch.zeros(len(COLUMNS), device=device)
    previous = 0
    start = time.monotonic()
    for k in range(1, steps + 1):
        ids = torch.randint(0, len(valid[0]), (BATCH,), device=device, generator=prng)
        row, i, j = (col[ids] for col in valid)
        lr = 0.0015 * min(k / 200.0, 1.0) * (0.1 + 0.45 * (1.0 + math.cos(math.pi * k / steps)))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss, monitor = objective(model, arm, data, row, i, j)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sums += monitor
        if k in (1, 100, steps) or k % 1000 == 0:
            require(torch.isfinite(sums).all(), "Non-finite loss")
            values = (sums / (k - previous)).tolist()
            previous = k
            sums.zero_()
            metrics = quick(model, arm, dev, index)
            logs.append(dict(through=k, train=dict(zip(COLUMNS, values, strict=True)), dev=metrics))
            print(
                arm,
                seed,
                k,
                round(values[0], 4),
                round(metrics[0], 4),
                round(time.monotonic() - start, 2),
                flush=True,
            )
    final = dict(
        arm=arm,
        seed=seed,
        steps=steps,
        model=model.cpu().state_dict(),
        history=logs,
        params=sum(p.numel() for p in model.parameters()),
        teacher=sha(TEACHER),
        visual=sha(BASE),
        fit=sha(__file__),
        model_source=sha(Path(__file__).with_name("model.py")),
        cache=sha(DEST / "format.json"),
        sector=None if ARMS[arm][2] == "none" else sha(FIELDS / "index.json"),
    )
    file = dest / f"{arm}_{seed}.pt"
    tmp = file.with_suffix(".part")
    torch.save(final, tmp)
    tmp.replace(file)


def restore(folder, arm, seed, device, steps=STEPS):
    item = torch.load(folder / f"{arm}_{seed}.pt", map_location="cpu", weights_only=True)
    require((item["arm"], item["seed"], item["steps"]) == (arm, seed, steps), "Wrong weights")
    require(item["history"][-1]["through"] == steps, "Incomplete fit")
    net = Contrast()
    net.load_state_dict(item["model"], strict=True)
    return net.eval().requires_grad_(False).to(device)


def train(arms, seeds, device="cuda", dest=OUT, steps=STEPS):
    require(dest != OUT or steps == STEPS, "Use a separate folder for smoke tests")
    dest.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    data = load("train", device, ground=any(ARMS[k][-1] != "none" for k in arms))
    dev = load("dev", device, ground=False)
    valid = data["valid"].nonzero(as_tuple=True)
    print("Pair counts", len(valid[0]), dev["valid"].sum().item(), flush=True)
    for seed in seeds:
        for arm in arms:
            if (dest / f"{arm}_{seed}.pt").exists():
                restore(dest, arm, seed, device, steps)
                continue
            fit(arm, seed, data, valid, dev, dest, steps, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--dest", type=Path, default=OUT)
    cli.add_argument("--steps", type=int, default=STEPS)
    cli.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    cli.add_argument("--seeds", nargs="+", type=int, default=[0])
    train(**vars(cli.parse_args()))
