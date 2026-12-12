"""An object-centric joint embedding predictor for pick and place.

The reference frame is the robot's palm and the same learned contact model
is reused for each visually selected cube. Its freely moving portion is a
calibrated translation and yaw. The remaining action-dependent embedding
captures the deviations of the gripper and object from that prediction.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def local_angle(x):
    c, s = x[..., 15], x[..., 16]
    cc, ss = c * c - s * s, 2 * s * c
    p, q = cc * cc - ss * ss, 2 * cc * ss
    t, u = x[..., 22], x[..., 23]
    return torch.stack([p * t + q * u, p * u - q * t], -1)


def net(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


class GripJEPA(nn.Module):
    def __init__(self, hidden=256, code=48):
        super().__init__()
        self.cfg = dict(hidden=hidden, code=code)
        self.register_buffer("mean", torch.zeros(24))
        self.register_buffer("scale", torch.ones(24))
        self.register_buffer("step_scale", torch.ones(24))
        self.register_buffer("kernel", torch.eye(4))
        self.encoder = net(32, 128, code)
        self.interact = nn.Sequential(
            nn.Linear(32 + code + 5, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 24 + code),
        )

    def features(self, x):
        r = x[..., 19:22] - x[..., 12:15]
        close = (-0.5 * (r / 0.27).square().sum(-1, keepdim=True)).exp()
        raw = torch.cat(
            [
                ((x - self.mean) / self.scale).clamp(-6, 6),
                local_angle(x),
                r.clamp(-1, 1) * 3.0,
                close,
                close * r[..., :2] * 22,
            ],
            -1,
        )
        return raw

    def code(self, x):
        return self.encoder(self.features(x))

    def step(self, x, a):
        feat = self.features(x)
        h = self.encoder(feat)
        r = self.interact(torch.cat([feat, h, a], -1))
        delta = a[..., :4] @ self.kernel
        c, s = x[..., 15], x[..., 16]
        ds, dc = delta[..., 3].sin(), delta[..., 3].cos() - 1
        drift = torch.cat(
            [delta[..., :3], (c * dc - s * ds)[..., None], (s * dc + c * ds)[..., None]], -1
        )
        z = x + r[..., :24] * self.step_scale + F.pad(drift, (12, 7))
        return z, h + r[..., 24:]

    def loss(self, x, a):
        z = x[:, 0]
        losses = []
        for i in range(a.shape[1]):
            z, r = self.step(z, a[:, i])
            y = x[:, i + 1]
            dist = F.smooth_l1_loss(
                (z - y) / self.step_scale, torch.zeros_like(y), beta=0.3, reduction="none"
            )
            code = F.smooth_l1_loss(r, self.code(y), beta=0.12)
            pose = dist[:, 12:17].mean()
            cube = dist[:, 19:22].mean()
            grip = dist[:, 17:19].mean()
            other = dist.mean()
            losses.append(torch.stack([pose, cube, grip, other, code]))
        comp = torch.stack(losses).mean(0)
        loss = comp @ x.new_tensor([0.9, 0.45, 0.25, 0.60, 0.40])
        return loss, comp.detach()

    def rollout(self, x, a):
        states = []
        for k in range(a.shape[-2]):
            x, _ = self.step(x, a[..., k, :])
            states.append(x)
        return torch.stack(states, -2)


def replay(count, validation, device):
    from .bench import play

    with np.load(play(count, validation)) as d:
        x = d["observations"]
        a = d["actions"]
        terminal = d["terminals"]
    b = x[:, 19:].reshape(len(x), count, 9)
    dist = np.linalg.norm(b[:, :, :3] - x[:, None, 12:15], axis=-1)
    index = dist.argmin(1)
    r = np.arange(len(x))
    rows = r[(r % 1001) < 996]
    assert np.all(r[terminal] % 1001 == 1000)
    near = rows[dist[rows, index[rows]] < 0.5]
    beta = np.arctan2(b[..., 8], b[..., 7])
    obj = np.concatenate(
        [b[:, :, :3], np.cos(beta * 4)[..., None], np.sin(beta * 4)[..., None]], -1
    )
    vals = [
        torch.as_tensor(v, device=device) for v in (x[:, :19].copy(), a, obj, index, rows, near)
    ]
    return vals


def sample(data, bs, h):
    x, a, obj, idx, rows, near = data
    z = x.device

    def draw(r, n):
        return r[torch.randint(len(r), (n,), device=z)]

    r = torch.cat([draw(rows, bs // 2), draw(near, bs - bs // 2)])
    j = r[:, None] + torch.arange(h + 1, device=z)
    # Follow the selected instance, even if another cube becomes closer.
    b = obj[j, idx[r, None]]
    return torch.cat([x[j], b], -1), a[j[:, :-1]]


def train(seed=0, steps=12500, bs=1536, lr=0.0018, device="cuda", count=3, save=None):
    t = time.monotonic()
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = GripJEPA().to(device)
    tr, va = (replay(count, v, device) for v in [False, True])
    x, a = sample(tr, 100000, 1)
    model.mean.copy_(x[:, 0].mean(0))
    model.scale.copy_(x[:, 0].std(0).clamp_min(0.04))
    # Learn the free response from contact-free transitions of the play set.
    free = (x[:, 0, 14] > 0.6) & (x[:, 0, 18] < 0.03)
    theta = torch.atan2(x[:, :, 16], x[:, :, 15]).diff(dim=1)
    y = torch.cat([x[:, 1, 12:15] - x[:, 0, 12:15], theta.sin()], -1)
    m = a[free, 0, :4].double()
    target = y[free].double()
    k = torch.linalg.lstsq(m, target).solution
    for _ in range(4):
        e = (m @ k - target).norm(dim=-1)
        w = 1 / (1 + (e / 0.04).square())
        k = torch.linalg.solve((m.T * w) @ m, (m.T * w) @ target)
    model.kernel.copy_(k.float())
    scale = x.diff(dim=1)[:, 0].std(0).clamp_min(0.025)
    scale[12:17] = 0.04
    scale[19:22] = 0.09
    model.step_scale.copy_(scale)
    print(
        "kernel",
        model.kernel.cpu().numpy(),
        "params",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=device == "cuda")
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, steps, pct_start=0.06, cycle_momentum=False, final_div_factor=20.0
    )
    path = Path(save or f"models/grip_{seed}.pt")
    log = []
    for i in range(steps):
        horizon = 1 if i < 0.3 * steps else 2 if i < 0.65 * steps else 4
        opt.zero_grad(set_to_none=True)
        loss, v = model.loss(*sample(tr, bs, horizon))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), list(model.parameters()), max(0.015, 1 / (i + 1))
            )
            if i % 500 == 0 or i == steps - 1:
                xx, aa = sample(va, 4096, 4)
                end = ema.rollout(xx[:, 0], aa)
                z = end - xx[:, 1:]
                mae = (z[:, :, 12:15].norm(dim=2) * 100).mean(0)
                ce = (z[:, :, 19:22].norm(dim=2) * 100).mean(0)
                print(
                    i,
                    horizon,
                    v.cpu().numpy().round(4),
                    "arm_mm",
                    mae.cpu().numpy().round(2),
                    "cube_mm",
                    ce.cpu().numpy().round(2),
                    round(time.monotonic() - t, 2),
                    flush=True,
                )
                log.append(
                    dict(
                        step=i,
                        k=horizon,
                        train=v.tolist(),
                        arm_mae_mm=mae.tolist(),
                        cube_mae_mm=ce.tolist(),
                        seconds=time.monotonic() - t,
                    )
                )
                if i % 2000 == 0 or i == steps - 1:
                    torch.save(
                        dict(
                            config=model.cfg,
                            model=ema.state_dict(),
                            steps=steps,
                            step=i,
                            seed=seed,
                            count=count,
                            bs=bs,
                            lr=lr,
                            log=log,
                        ),
                        path.with_suffix(".tmp"),
                    )
                    path.with_suffix(".tmp").replace(path)


def load(file):
    ck = torch.load(file, map_location="cpu", weights_only=True)
    assert ck["steps"] == ck["step"] + 1
    m = GripJEPA(**ck["config"])
    m.load_state_dict(ck["model"])
    return m.eval().requires_grad_(False)
