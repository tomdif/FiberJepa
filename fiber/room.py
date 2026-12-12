"""Low-dimensional navigation instance of Fiber-JEPA."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .anchor import Fiber, dct, fit_kernel
from .data import Archive
from .vision import observe


class Room(nn.Module):
    def __init__(self, kernel, h=25):
        super().__init__()
        self.anchor = Fiber(kernel, h)
        self.register_buffer("modes", dct(h, 6)[1:])
        self.register_buffer("freq", torch.tensor([0.04, 0.09, 0.19]))
        self.encoder = nn.Sequential(nn.Linear(14, 64), nn.SiLU(), nn.Linear(64, 16))
        self.residual = nn.Sequential(
            nn.Linear(20, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2)
        )
        self.path_head = nn.Sequential(
            nn.Linear(38, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 10)
        )

    def encode(self, q):
        x = (q - 112.0) / 60.0
        phase = (q.unsqueeze(-1) * self.freq).flatten(-2)
        u = self.encoder(torch.cat([x, phase.sin(), phase.cos()], -1))
        return torch.cat([x, torch.tanh(u)], -1)

    def step(self, q, a):
        z = self.encode(q)
        return q + a @ self.anchor.kernel[0] + 5 * self.residual(torch.cat([z, a], -1))

    def proposal(self, q, g):
        inp = torch.cat([self.encode(q), self.encode(g), (g - q) / 50], -1)
        coeff = self.path_head(inp).unflatten(-1, (5, 2))
        return self.modes.T @ coeff

    def loss(self, q, a):
        B = len(q)
        # endpoint-preserving inverse, ignore the displacement component
        act = self.proposal(q[:, 0], q[:, -1])
        inv = ((self.modes @ (act - a)) ** 2).mean()
        # predict a free-running segment and compare in the shared chart
        j = torch.randint(0, a.shape[1] - 2, (B,), device=q.device)
        i = torch.arange(B, device=q.device)
        x = q[i, j]
        pred = []
        for k in range(3):
            x = self.step(x, a[i, j + k])
            pred.append(x)
        pred = torch.stack(pred, 1)
        y = q[i[:, None], j[:, None] + torch.arange(1, 4, device=q.device)]
        latent = F.mse_loss(self.encode(pred), self.encode(y))
        err = F.smooth_l1_loss(pred, y, beta=0.4)
        return err + latent + inv * 0.08, err, inv

    def plan(self, q, g, mode="fiber", proposals=64):
        delta = g - q
        via = self.proposal(q, g)

        def proj(a):
            return self.anchor.project(a, delta[:, None], bound=1.0, iters=6)

        if mode == "linear":
            return proj(torch.zeros_like(via[:, None]))[:, 0]
        if mode == "inverse":
            return proj(via[:, None])[:, 0]
        # Deterministic bank of smooth deviations in the response kernel.
        gen = torch.Generator().manual_seed(1900)
        w = torch.randn(proposals, 5, 2, generator=gen).to(q)
        w[:2] = 0
        w = w / torch.arange(1, 6, device=q.device)[:, None] * 1.8
        shape = via[:, None] + self.modes.T @ w
        shape[:, 0] = 0
        plan = proj(shape)
        qhat = q[:, None].expand(-1, proposals, -1)
        risk = 0
        for a in plan.unbind(2):
            nxt = self.step(qhat, a)
            risk = risk + (nxt - qhat - a @ self.anchor.kernel[0]).square().sum(-1)
            qhat = nxt
        # Prefer paths that rarely demand a correction to the free motion.
        cost = (
            (qhat - g[:, None]).square().sum(-1) + 0.25 * risk + 0.025 * plan.square().sum((-2, -1))
        )
        return plan[torch.arange(len(plan)), cost.argmin(1)]


class RoomPolicy:
    def __init__(self, model, mode="fiber", proposals=64):
        self.model = model.eval()
        self.mode = mode
        self.proposals = proposals
        self.meta = dict(model="Room", mode=mode, proposals=proposals if mode == "fiber" else 1)

    def __call__(self, obs):
        q, g = (torch.from_numpy(observe("tworoom", im)) for im in (obs.current, obs.goal))
        return self.model.plan(q, g, self.mode, self.proposals).cpu().numpy()


def train(seed=0, steps=4000, device="cpu", bs=512, root="data", out=None):
    torch.manual_seed(seed)
    with Archive("tworoom", root) as db:
        env = db.episodes
        action = db.act
    q = np.load(Path(root) / "tworoom.optical.npy")
    kernel = fit_kernel(q, action, env.windows(1), taps=1)
    print("response", kernel, flush=True)
    model = Room(kernel).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, steps, pct_start=0.06)
    rows = torch.tensor(env.windows(25), device=device)
    x = torch.from_numpy(q).to(device)
    a = torch.from_numpy(action).to(device)
    t = time.monotonic()
    for step in range(steps):
        idx = rows[torch.randint(len(rows), (bs,), device=device), None] + torch.arange(
            26, device=device
        )
        loss, err, inv = model.loss(x[idx], a[idx[:, :-1]])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        if step % 500 == 0 or step == steps - 1:
            print(
                seed,
                step,
                float(err.detach()),
                float(inv.detach()),
                time.monotonic() - t,
                flush=True,
            )
    model.cpu().eval()
    if out:
        torch.save(dict(seed=seed, model=model.state_dict(), steps=steps), out)
    return model


def load(path):
    v = torch.load(path, map_location="cpu", weights_only=True)
    net = Room(v["model"]["anchor.kernel"].numpy())
    net.load_state_dict(v["model"])
    return net.eval()
