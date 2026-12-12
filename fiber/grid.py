"""Local wall interaction codes and long-range motion on a visual grid."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .anchor import Fiber, dct, fit_kernel
from .route import Routes
from .vision import room_frame


def walls(a, b):
    # The agent or distractor can briefly occlude a piece of the wall.
    return ((a.max(-1) < 75) | (b.max(-1) < 75)).astype(np.uint8)


def field(mask):
    """Local chart: clearance and normal to the closest wall."""
    d = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    nx = cv2.Sobel(d, cv2.CV_32F, 1, 0) / 8
    ny = cv2.Sobel(d, cv2.CV_32F, 0, 1) / 8
    return np.stack((np.minimum(d, 24) / 12, nx, ny), -1).astype(np.float32)


class Grid(nn.Module):
    """Learn a wall interaction chart and free-motion residual from images."""

    def __init__(self, kernel, h):
        super().__init__()
        self.anchor = Fiber(kernel, h)
        self.h = h
        self.register_buffer("modes", dct(h, 5)[1:])
        self.encoder = nn.Sequential(nn.Linear(3, 48), nn.SiLU(), nn.Linear(48, 16), nn.Tanh())
        self.field = nn.Sequential(
            nn.Linear(21, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 21)
        )

    def code(self, f):
        return torch.cat([f, self.encoder(f)], -1)

    def step(self, f, a):
        d = self.field(torch.cat([self.code(f), a], -1))
        ideal = a @ self.anchor.kernel[0]
        # Predict blocked movement, with a vanishing correction in free space.
        taper = (1.5 - f[..., :1]).clamp(0, 1)
        return ideal * (1 - taper * d[..., :2]), d[..., 2:]

    def loss(self, f, a, dq, fg):
        delta, emb = self.step(f, a)
        return F.smooth_l1_loss(delta, dq, beta=0.1) + 0.3 * F.smooth_l1_loss(
            emb, self.code(fg), beta=0.1
        )

    def cost_field(self, features):
        x = features.reshape(-1, 3)
        u = -F.normalize(x[..., 1:3], dim=-1)
        change, _ = self.step(x, u)
        blocked = (u @ self.anchor.kernel[0] - change).norm(dim=-1)
        return blocked.view(*features.shape[:2])

    def plan(self, q, routes, features, n=24):
        v = routes.diff(dim=1) @ torch.inverse(self.anchor.kernel[0])
        target = routes[:, -1] - q
        gen = torch.Generator().manual_seed(900)
        noise = torch.randn(n, 4, 2, generator=gen) * 0.55
        noise[:2] = 0.0
        paths = v[:, None] + self.modes.T @ noise
        paths[:, 1] = 0.0
        cand = self.anchor.project(paths, target[:, None], bound=1.0, iters=5)
        x = q[:, None].expand(-1, n, -1)
        batch = torch.arange(len(q))[:, None]
        cost = 0.0
        for j, u in enumerate(cand.unbind(2)):
            xi, yi = x.round().long().clamp(0, 223).unbind(-1)
            field = features[batch, yi, xi]
            motion, _ = self.step(field, u)
            blocked = (motion - u @ self.anchor.kernel[0]).square().sum(-1)
            x = x + motion
            cost = (
                cost
                + 0.7 * blocked
                + 0.05 * u.square().sum(-1)
                + 0.006 * (x - routes[:, None, j + 1]).square().sum(-1)
            )
        cost = cost + (x - routes[:, None, -1]).square().sum(-1)
        return cand[torch.arange(len(q)), cost.argmin(-1)]


def train_grid(task, seed=0, steps=4000, bs=1024):
    torch.manual_seed(seed)
    with np.load(f"data/{task}.grid.npz") as f:
        a = f["a"]
        dq = f["next_z"] - f["z"]
        features = f["obs"]
        targets = f["next_obs"]
        # Learn the free impulse response by robust regression on uncongested moves.
        valid = np.flatnonzero(features[:, 0] > 1.2)
        z = np.zeros((len(a) * 2, 2), np.float32)
        z[1::2] = dq
        k = fit_kernel(z, np.repeat(a, 2, 0), 2 * valid, taps=1)
        episodes = f["episodes"]
        if task == "fourroom" and episodes.min() < 150:
            raise ValueError("rebuild grid cache without the validation prefix")
    print(task, "kernel", k, flush=True)
    h = 10 if task == "fourroom" else 25
    net = Grid(k, h)
    data = [torch.as_tensor(x, dtype=torch.float32) for x in (features, a, dq, targets)]
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.004, steps, pct_start=0.07)
    log = []
    for i in range(steps):
        idx = torch.randint(len(a), (bs,))
        loss = net.loss(*(x[idx] for x in data))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        if i % 1000 == 0 or i == steps - 1:
            log.append(float(loss.detach()))
            print(i, log[-1], flush=True)
    path = Path(f"models/grid_{task}_{seed}.pt")
    path.parent.mkdir(exist_ok=True, parents=True)
    torch.save(
        dict(
            seed=seed,
            model=net.state_dict(),
            task=task,
            h=h,
            steps=steps,
            episodes=episodes.tolist(),
            log=log,
        ),
        path,
    )
    return path


class GridPolicy:
    def __init__(self, path, n=24, mode="fiber"):
        from .evaluate import sha

        d = torch.load(path, map_location="cpu", weights_only=True)
        self.task = d["task"]
        if self.task == "fourroom" and min(d["episodes"]) < 150:
            raise ValueError("FourRoom validation episodes present in model training split")
        self.model = Grid(d["model"]["anchor.kernel"].numpy(), d["h"])
        self.model.load_state_dict(d["model"])
        self.model.eval()
        self.mode = mode
        self.speed = float(np.diagonal(self.model.anchor.kernel[0].numpy()).mean())
        self.n = n
        self.cache = {}
        self.meta = dict(
            model="Grid",
            task=self.task,
            mode=mode,
            n=n,
            seed=d["seed"],
            ckpt=sha(path),
            parameters=sum(x.numel() for x in self.model.parameters()),
        )

    def chart(self, current, goal):
        # Smooth over small occlusions. The location, orientation and gaps
        # of the walls all come from current or goal pixels.
        mm = walls(current, goal)
        mm = cv2.morphologyEx(mm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        mask = np.packbits(mm)
        key = mask.tobytes()
        if key not in self.cache:
            if len(self.cache) > 12:
                self.cache.clear()
            desc = torch.from_numpy(field(mm))
            penalty = (
                8 * self.model.cost_field(desc).numpy()
                if self.mode == "fiber"
                else np.zeros_like(mm, dtype=float)
            )
            graph = Routes(1 - mm[::2, ::2], 2.0, margin=7.5, penalty=penalty[::2, ::2])
            self.cache[key] = graph, desc
        return self.cache[key]

    def __call__(self, obs):
        features = []
        routes = []
        H = self.model.h
        for im, goal in zip(obs.current, obs.goal):
            q, g = np.asarray(room_frame(im)), np.asarray(room_frame(goal))
            graph, desc = self.chart(im, goal)
            p = graph.path(q, g)
            t = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
            at = np.arange(H + 1) * min(0.93 * self.speed, t[-1] / H)
            route = np.stack([np.interp(at, t, xi) for xi in p.T], -1)
            features.append(desc)
            routes.append(route)
        curves = torch.as_tensor(np.stack(routes), dtype=torch.float32)
        if self.mode == "geometry":
            return (
                (curves.diff(dim=1) @ torch.inverse(self.model.anchor.kernel[0]))
                .clamp(-1, 1)
                .numpy()
            )
        return self.model.plan(curves[:, 0], curves, torch.stack(features), self.n).numpy()
