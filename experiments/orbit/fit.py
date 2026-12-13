"""Train a one-step contact predictor on four PAARBench training shapes only."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.transfer.records import require, sha
from fiber.orbit.model import HOME, Contact
from fiber.pro.model import local

from .data import DIGESTS, TRAIN, prepare


def reflect(x):
    a = x.new_ones(x.shape[-1])
    a[[1, 4, 9, 11, 12]] = -1
    return a


def flip(batch):
    state, cmd, nxt, gate, target = batch
    s = reflect(state)
    c = cmd.new_tensor([1, -1] + [1, -1, 1, 1, -1, 1, 1] * 3)
    d = target.new_tensor([1, -1, -1])
    return state * s, cmd * c, nxt * s, gate, target * d


@torch.no_grad()
def features(model, data):
    x, nxt, u, boxes = data
    state, cmd, world, _, _, gate = model.inputs(x, u, boxes)
    z = model.observe(nxt, boxes)[0]
    phase = local(nxt[:, 4:6], x[:, 4:6])
    delta = local(nxt[:, 2:4] - x[:, 2:4], world)
    label = torch.cat([delta / 22, torch.atan2(phase[:, 1:], phase[:, :1]) / 0.32], -1)
    return state, cmd, z, gate[:, None], label


def loss(model, teacher, state, cmd, nxt, gate, target):
    y, z = model(state, cmd)
    with torch.no_grad():
        want = teacher.encoder(nxt)
    error = F.smooth_l1_loss(y[:, :3] * gate, target, beta=0.08)
    forecast = F.smooth_l1_loss(y[:, 3:], want)
    z = z - z.mean(0)
    var = F.relu(0.72 - (z.square().mean(0) + 1.0e-5).sqrt()).mean()
    corr = z.T @ z / len(z)
    cov = (corr.square().sum() - corr.diag().square().sum()) / len(corr)
    return torch.stack((error, forecast, var, cov))


@torch.no_grad()
def validation(model, data):
    state, cmd, _, gate, target = data
    value = model(state, cmd)[0][:, :3] * gate - target
    position = value[:, :2].norm(dim=-1) * 22
    turn = value[:, 2].abs() * 0.32
    moving = target[:, :2].norm(dim=-1) * 22 > 0.2
    return dict(
        n=len(state),
        moving=int(moving.sum()),
        mean_shift_error=float(position.mean()),
        mean_turn_error=float(turn.mean()),
        moving_shift=float(position[moving].mean()),
        moving_turn=float(turn[moving].mean()),
        moving_shift_p95=float(position[moving].quantile(0.95)),
        moving_turn_p95=float(turn[moving].quantile(0.95)),
    )


def fit(folder, out, seed, batch, steps, device, motion_only=False):
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    out.mkdir(exist_ok=True, parents=True)
    name = "motion" if motion_only else "orbit"
    path = out / f"{name}_{seed}.pt"
    require(not path.exists(), "Output exists")
    data, train, response = prepare(folder)
    model = Contact().to(device)
    model.response.copy_(response)
    teacher = copy.deepcopy(model).requires_grad_(False).eval()
    params = list(model.parameters())
    ema = list(teacher.parameters())
    train = train.to(device)
    parts = [
        features(model, [q[i : i + 32768].to(device) for q in data])
        for i in range(0, len(train), 32768)
    ]
    combined = [torch.cat(items, 0) for items in zip(*parts, strict=True)]
    base = [q[train] for q in combined]
    valid = [q[~train] for q in combined]
    mirror = flip(base)
    examples = [torch.cat([a, b], 0) for a, b in zip(base, mirror, strict=True)]
    del mirror, parts, combined, data
    require(all(torch.isfinite(q).all() for q in examples), "Training inputs")
    opt = torch.optim.AdamW(params, lr=0.002, weight_decay=0.015, fused=device == "cuda")
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=6.0e-5)
    weights = torch.tensor([1.0, 0.0 if motion_only else 0.05, 0.012, 0.0015], device=device)

    def grad():
        opt.zero_grad(set_to_none=True)
        j = torch.randint(len(examples[0]), (batch,), device=device)
        vec = loss(model, teacher, *(q[j] for q in examples))
        (weights * vec).sum().backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        return vec.detach()

    log = []
    cap = None
    total = torch.zeros(4, device=device)
    n = 0
    for step in range(steps):
        if step == 10 and device == "cuda":
            torch.cuda.synchronize()
            cap = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cap):
                vec = grad()
        if cap is None:
            vec = grad()
        else:
            cap.replay()
        opt.step()
        sch.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, params, max(0.01, 1.0 / (step + 1)))
            total += vec
            n += 1
            if step == 0 or (step + 1) % 2500 == 0 or step + 1 == steps:
                require(torch.isfinite(total).all(), "Loss")
                val = validation(teacher, valid)
                seconds = round(time.monotonic() - started, 2)
                print(
                    step + 1,
                    *[round(v, 5) for v in (total / n).tolist()],
                    val["moving_shift"],
                    val["moving_turn"],
                    seconds,
                    flush=True,
                )
                log.append(
                    dict(step=step + 1, loss=(total / n).tolist(), validation=val, seconds=seconds)
                )
                total.zero_()
                n = 0
    with path.open("xb") as f:
        torch.save(
            dict(
                model=teacher.state_dict(),
                train=int(train.sum()),
                validation=int((~train).sum()),
                log=log,
                data=DIGESTS,
                batch=batch,
                steps=steps,
                seed=seed,
                **(dict(motion_only=True) if motion_only else {}),
                response=response.tolist(),
            ),
            f,
        )
    print(path, sha(path), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=TRAIN)
    cli.add_argument("--out", type=Path, default=HOME)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--batch", type=int, default=2048)
    cli.add_argument("--motion-only", action="store_true")
    cli.add_argument("--steps", type=int, default=20000)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    fit(**vars(cli.parse_args()))
