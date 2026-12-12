"""Conditional rectified flow on smooth paths in the endpoint fiber.

Fit a distribution rather than a single mean for the null-space component.
Speed and absolute orientation are factored out. A longer demonstrated path
may be contracted into a shorter planning horizon without changing its shape.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .anchor import dct, fit_kernel
from .data import Archive
from .push import local, rot


def context(z, g, prev, length):
    t = z[..., 4:6]
    f0 = local(z[..., :2] - z[..., 2:4], t)
    f1 = local(g[..., :2] - g[..., 2:4], t)
    df = local(g[..., 2:4] - z[..., 2:4], t)
    rel = local(g[..., 4:6], t)
    u = local(prev, t)
    return torch.cat([f0 / 45, f1 / 45, df / 35, rel, u * 4, length / 40.0], -1)


class Skip(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.m = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, x):
        return x + self.m(x)


class PathFlow(nn.Module):
    def __init__(self, width=384, k=12, depth=5):
        super().__init__()
        self.cfg = dict(width=width, k=k, depth=depth)
        self.k = k
        self.register_buffer("scale", torch.ones(k, 1))
        self.register_buffer("frequency", torch.arange(1, 5, dtype=torch.float32) * torch.pi)
        self.register_buffer("reflect", torch.tensor([-1, 1, -1, 1, -1, 1, 1, -1, -1, 1, 1.0]))
        self.register_buffer("flip", torch.tensor([-1.0, 1.0]))
        # Encode the goal separately so each update can compare context and current path.
        self.embed = nn.Sequential(nn.Linear(11, 192), nn.SiLU(), nn.Linear(192, 96))
        self.velocity = nn.Sequential(
            nn.Linear(k * 2 + 96 + 9, width),
            *[Skip(width) for _ in range(depth)],
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, k * 2),
        )

    def update(self, c, mu, t):
        phase = t * self.frequency
        q = torch.cat([mu.flatten(-2), c, phase.sin(), phase.cos(), t], -1)
        return self.velocity(q).float().view_as(mu)

    def loss(self, cond, y, augment=True):
        b = len(y)
        if augment:
            sign = torch.rand(b, 1, device=y.device) < 0.5
            cond = torch.where(sign, self.reflect * cond, cond)
            y = torch.where(sign[..., None], self.flip * y, y)
            # History dropout and slight centroid jitter.
            cond = cond + torch.randn_like(cond) * 0.008
            cond[:, 8:10] = cond[:, 8:10] * (torch.rand(b, 1, device=y.device) > 0.30)
        c = self.embed(cond)
        x = torch.randn_like(y)
        y = y / self.scale
        t = torch.rand(b, 1, device=y.device)
        v = self.update(c, x + (y - x) * t[..., None], t)
        return (v - y + x).square().mean()

    def sample(self, z, g, prev, length, noise, steps=7, tmp=1.0):
        # z,g are (batch,6), length is (samples,), noise is (samples,k,2).
        b, n = len(z), len(noise)

        def expand(x):
            return x[:, None].expand(b, n, -1)

        cond = context(expand(z), expand(g), expand(prev), length[None, :, None].expand(b, -1, -1))
        c = self.embed(cond)
        x = noise[None].expand(b, -1, -1, -1) * tmp
        for i in range(steps):
            t = z.new_full((b, n, 1), i / steps)
            x = x + self.update(c, x, t) / steps
        return rot(x * self.scale, z[:, None, None, 4:6])


def build_data(root, full, k, horizons, device):
    z = np.load(Path(root) / ("pusht.full.npy" if full else "pusht.optical.npy"))
    with Archive("pusht", root, prefix=len(z)) as d:
        ep = d.episodes
        a = d.act[: len(z)]
    kernel = fit_kernel(z[:, :2], a, ep.windows(1, 2))
    ok = np.isfinite(z).all(1)
    data = {}
    for split in ("train", "val"):
        ids = ep.windows(min(horizons), history=2, split=split)
        ids = ids[ok[ids]]
        for h in horizons:
            rows = ids[ep.left[ids] >= h]
            rows = rows[ok[rows + h]]
            data[split, h] = torch.as_tensor(rows, device=device)
    act = torch.as_tensor(a, device=device)
    obs = torch.as_tensor(z, device=device)
    basis = {h: dct(h, k + 1)[1:].to(device) * (h / 25) ** 0.5 for h in horizons}
    taps = {h: torch.arange(h, device=device) for h in horizons}

    def batch(split, h, bs):
        eligible = data[split, h]
        r = eligible[torch.randint(len(eligible), (bs,), device=device)]
        v = obs[r]
        info = context(v, obs[r + h], act[r - 1], v.new_full((bs, 1), h))
        coeff = basis[h] @ act[r[:, None] + taps[h]]
        return info, local(coeff, v[:, None, 4:6])

    print("rows", [(h, len(data["train", h])) for h in horizons], flush=True)
    return batch, kernel


def train(
    seed=0,
    device="cuda",
    steps=20000,
    bs=2048,
    full=False,
    hidden=384,
    depth=5,
    k=12,
    lr=0.0012,
    root="data",
    save=None,
):
    t0 = time.monotonic()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PathFlow(hidden, k, depth).to(device)
    horizons = [15, 20, 25, 30, 35, 40, 50, 60, 75]
    assert k < min(horizons)
    batch, kernel = build_data(root, full, k, horizons, device)
    scale = (
        torch.cat([batch("train", h, 4096)[1] for h in horizons])
        .square()
        .mean((0, -1))
        .sqrt()
        .clamp_min(0.08)
    )
    model.scale.copy_(scale[:, None])
    print(
        "scale",
        scale.tolist(),
        "parameters",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=device == "cuda")
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, steps, pct_start=0.05, cycle_momentum=False, final_div_factor=20.0
    )
    path = Path(save or f"models/path_{seed}.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    log = []
    total = torch.zeros((), device=device)
    count = 0
    for i in range(steps):
        h = int(rng.choice(horizons))
        info, y = batch("train", h, bs)
        loss = model.loss(info, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), list(model.parameters()), max(0.01, 1 / (i + 1))
            )
            total += loss.detach()
            count += 1
            if i % 500 == 0 or i == steps - 1:
                dev = [
                    ema.loss(*batch("val", u, bs), augment=False).item() for u in [15, 25, 40, 75]
                ]
                entry = dict(
                    step=i, seconds=time.monotonic() - t0, train=total.item() / count, dev=dev
                )
                log.append(entry)
                print(
                    i,
                    "train",
                    round(entry["train"], 4),
                    "dev",
                    np.round(dev, 4),
                    "time",
                    round(entry["seconds"], 1),
                    flush=True,
                )
                count = 0
                total.zero_()
                if i % 2000 == 0 or i == steps - 1:
                    torch.save(
                        dict(
                            model=ema.state_dict(),
                            config=model.cfg,
                            seed=seed,
                            log=log,
                            step=i,
                            steps=steps,
                            bs=bs,
                            full=full,
                            lr=lr,
                            kernel=torch.tensor(kernel),
                        ),
                        path.with_suffix(".tmp"),
                    )
                    path.with_suffix(".tmp").replace(path)


def load(path, device):
    x = torch.load(path, map_location="cpu", weights_only=True)
    assert x["steps"] == x["step"] + 1
    net = PathFlow(**x["config"])
    net.load_state_dict(x["model"])
    return net.requires_grad_(False).eval().to(device)
