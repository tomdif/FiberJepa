"""Calibrate two visual roles from image changes and control sequences.

Balanced sampling, no domain labels and no ground-truth poses. The encoder
receives a single frame. Future measurements train its attention only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fiber.shared.roles import Roles, choose, tapped

from .data import TASKS, check, digest, signature
from .parts_cache import FOLDER
from .plain import DEFAULT, SEEDS


class Data:
    def __init__(self, device, parent):
        self.device = device
        offset = 0
        images, actions, self.windows = [], [], []
        self.sha = {}
        for task in TASKS:
            ref = parent[task]
            with np.load(FOLDER / (task + ".npz"), allow_pickle=False) as p:
                y, a, r, j = (p[k] for k in ("y", "actions", "rows", "valid"))
                check(
                    p["source"].tobytes().hex() == digest("fiber/shared/parts.py"), "Image source"
                )
            check(
                signature(a) == ref["action_sha256"]
                and signature(r) == ref["source_rows"]
                and signature(r[j]) == ref["window_rows"]
                and len(y) == ref["frames"],
                "Training rows",
            )
            self.sha[task] = signature(y)
            images.append(torch.from_numpy(y).to(device))
            actions.append(torch.from_numpy(a).to(device))
            self.windows.append(torch.as_tensor(j + offset, device=device))
            offset += len(y)
        self.x = torch.cat(images)
        self.u = torch.cat(actions)
        self.m = torch.arange(26, device=device)
        self.t = torch.arange(-5, 25, device=device)

    def sample(self, n, shuffle=True):
        check(n % 4 == 0, "Equal tasks")
        ix = torch.cat(
            [j[torch.randint(len(j), (n // 4,), device=self.device)] for j in self.windows]
        )
        if shuffle:
            ix = ix[torch.randperm(n, device=self.device)]
        colors = self.x[ix[:, None] + self.m]
        u = self.u[ix[:, None] + self.t]
        return colors, u[:, :5], u[:, 5:]


def labels(x, actions):
    """Motion aligned with controls, then motion in another stable region."""
    g = x[:, ::5]
    mass, pos, r = g[..., 0], g[..., 1:3], g[..., 3]
    u = actions.unflatten(1, (5, 5)).sum(2)[..., :2]
    d = pos.diff(dim=1)
    speed = d.norm(dim=-1).mean(1)
    norm = (u.square().sum((1, 2))[:, None] * d.square().sum((1, 3)) + 1e-6).sqrt()
    alignment = ((u[:, :, None] * d).sum((1, 3)) / norm).square().clamp(0, 1)
    stable = torch.exp(-mass.std(1, correction=0) / 0.15 - r.std(1, correction=0) / 0.03)
    stable = stable * (mass.amin(1) > 1) * (r.mean(1) < 0.55)
    driven = speed * stable * (alignment + 0.01)
    indirect = speed * stable * (1 - 0.9 * alignment) * (mass.mean(1) * 0.5).exp()
    indirect.scatter_(1, driven.argmax(-1, keepdim=True), 0.0)
    weight = torch.stack((driven, indirect), 1)
    # A nearly stationary frame provides little information about identity.
    return weight / (weight.sum(-1, keepdim=True) + 0.005)


def reliability(selected, forecast):
    x, y = selected.unbind(-2)
    error = (x[:, 1:, 1:3] - x[:, :1, 1:3] - forecast).norm(dim=-1)
    ratio = error.mean(-1) / ((x[:, 1:, 1:3] - x[:, :1, 1:3]).norm(dim=-1).mean(-1) + 0.01)
    stable = y[..., 0].std(1, correction=0) / 0.08 + y[..., 3].std(1, correction=0) / 0.02
    return (torch.exp(-4 * ratio - stable) * y[..., 8:10].norm(dim=-1).mean(1)).clamp(0, 1)


@torch.no_grad()
def calibrate(model, data, n=128):
    """Robustly fit one observation-conditioned response over the pooled data."""
    design = []
    target = []
    for _ in range(n):
        x, h, u = data.sample(512)
        y = choose(x, model.identify(x[:, 0]))[:, :, 0]
        a = tapped(h, u).cumsum(1)[:, [0, 4, 9, 24]]
        b = model.basis(x[:, 0])
        mask = (y[..., 0].amin(1) > 1.5) & (y[..., 0].std(1) < 0.2)
        design.append((b[:, None, :, None] * a[:, :, None, :]).flatten(2)[mask].flatten(0, 1))
        target.append((y[:, [1, 5, 10, 25], 1:3] - y[:, :1, 1:3])[mask].flatten(0, 1))
    d = torch.cat(design).double()
    y = torch.cat(target).double()
    penalty = torch.eye(d.shape[1], device=d.device, dtype=torch.float64) * 0.05
    w = d.new_ones((len(d), 1))
    for _ in range(6):
        t = (w * d).T
        coeff = torch.linalg.solve(t @ d + penalty, t @ y)
        gap = (y - d @ coeff).norm(dim=-1, keepdim=True)
        w = 0.005 / gap.clamp_min(0.005)
    model.calibration.weight.copy_(coeff.reshape(model.calibration.in_features, -1).T.float())


def fit(seed, steps, device, dest):
    path = dest / f"roles_{seed}.pt"
    check(not path.exists(), "Existing fit")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    parent = DEFAULT / "shared_full_0.pt"
    records = torch.load(parent, map_location="cpu", weights_only=True)["data"]
    data = Data(device, records)
    net = Roles().to(device)
    log = {}
    for stage, layer in (("attention", net.attention), ("trust", net.trust)):
        opt = torch.optim.AdamW(layer.parameters(), lr=0.0015)
        count = steps if stage == "attention" else steps // 2
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, count, eta_min=0.0001)
        stats = []
        for j in range(count):
            x, h, u = data.sample(384)
            q = x[:, 0]
            if stage == "attention":
                loss = -(labels(x, u) * net.logits(q).log_softmax(-1)).sum(-1).mean()
            else:
                with torch.no_grad():
                    active = choose(x, net.identify(q))
                    travel = tapped(h, u).cumsum(1) @ net.kernel(q)
                    target = reliability(active, travel)
                loss = (net.confidence(q) - target).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if j % 500 == 0 or j == count - 1:
                value = float(loss.detach())
                print(stage, j, value, flush=True)
                stats.append([j, value])
        log[stage] = stats
        if stage == "attention":
            calibrate(net, data)
    net.eval()
    with torch.no_grad():
        x, h, u = data.sample(4096, shuffle=False)
        index = net.identify(x[:, 0])
        k = net.kernel(x[:, 0])
        conf = net.confidence(x[:, 0])
        probe = {}
        for task, group in zip(TASKS, torch.arange(len(x)).chunk(4), strict=True):
            pair = index[group].mode(0).values
            pct = (index[group] == pair).float().mean(0)
            taps = k[group].median(0).values
            test = dict(
                pair=pair.tolist(),
                frequency=pct.tolist(),
                confidence=float(conf[group].mean()),
                taps=taps.tolist(),
            )
            print(
                task,
                pair.tolist(),
                pct.tolist(),
                round(test["confidence"], 3),
                taps[[0, 1, 5, 6], [0, 1, 0, 1]].tolist(),
                flush=True,
            )
            probe[task] = test
    sources = {
        k: digest(k)
        for k in (
            "experiments/shared/roles.py",
            "fiber/shared/roles.py",
            "fiber/shared/parts.py",
            "experiments/shared/parts_cache.py",
            "benchmarks/shared/palette.json",
        )
    }
    dest.mkdir(exist_ok=True, parents=True)
    packet = dict(
        seed=seed,
        model={k: v.cpu() for k, v in net.state_dict().items()},
        variant="roles",
        steps=steps + steps // 2,
        step=steps + steps // 2 - 1,
        history=log,
        probes=probe,
        signatures=data.sha,
        sources=sources,
    )
    check(all(torch.isfinite(x).all() for x in packet["model"].values()), "Nonfinite")
    torch.save(packet, path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--dest", type=Path, default=DEFAULT)
    cli.add_argument("--seed", type=int, choices=SEEDS, default=0)
    cli.add_argument("--steps", type=int, default=4000)
    fit(**vars(cli.parse_args()))
