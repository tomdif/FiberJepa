"""A conditional trajectory flow and action-sensitive JEPA for Visual AntMaze."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .ant_vision import ROOT


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, x):
        return x + self.net(x)


def dense(i, h, o, layers=2):
    return nn.Sequential(
        nn.Linear(i, h),
        *(Residual(h) for _ in range(layers)),
        nn.LayerNorm(h),
        nn.SiLU(),
        nn.Linear(h, o),
    )


class Gait(nn.Module):
    """Model joint body dynamics, local visual displacement and a path posterior.

    The current state has the same 27 channels as H-JEPA: 13 body coordinates
    and 14 velocities. Absolute x and y are never model inputs.
    """

    def __init__(self, width=384, code=96):
        super().__init__()
        self.cfg = dict(width=width, code=code)
        self.register_buffer("mean", torch.zeros(27))
        self.register_buffer("std", torch.ones(27))
        self.enc = dense(27, 192, code, 1)
        self.norm = nn.LayerNorm(code)
        self.field = dense(27 + code + 80, width, 27 + code + 2, 3)
        self.flow = dense(27 + code + 2 + 2 + 4 + 80, width, 80, 3)

    def encode(self, x):
        s = (x - self.mean) / self.std
        return torch.cat((s, self.norm(self.enc(s))), -1)

    def predict(self, z, a):
        y = self.field(torch.cat((z, a.flatten(-2)), -1))
        return y[..., :2], y[..., 2:]

    def denoise(self, z, d, t, x):
        cond = torch.cat(
            (
                z,
                d,
                F.normalize(d, dim=-1),
                t,
                t.square(),
                (math.pi * t).sin(),
                (math.pi * t).cos(),
                x.flatten(-2),
            ),
            -1,
        )
        return self.flow(cond).unflatten(-1, (10, 8))

    def loss(self, x, y, act, d):
        z = self.encode(x)
        zn = self.encode(y)
        disp, pred = self.predict(z, act)
        t = torch.rand_like(d[..., :1]) * 0.95
        t = torch.where(torch.rand_like(t) < 0.18, 0.0, t)
        noise = torch.randn_like(act) * 0.8
        # Denoising endpoint of a linear flow from noise to a demonstration.
        u = act * t.unsqueeze(-1) + noise * (1 - t.unsqueeze(-1))
        flow = self.denoise(z, d, t, u)
        inv = (flow - act).square().mean()
        trans = F.smooth_l1_loss(pred[..., :27], zn[..., :27], beta=0.25)
        jepa = F.mse_loss(pred[..., 27:], zn[..., 27:])
        reg = F.relu(0.7 - z[..., 27:].std(0)).mean()
        drift = F.smooth_l1_loss(disp, d, beta=0.15)
        loss = inv + 3 * drift + 0.2 * trans + 0.1 * jepa + 0.07 * reg
        return loss, torch.stack([loss, inv, trans, jepa, reg, drift]).detach()

    def sample(self, z, d, noise, steps=6):
        x = noise
        for j in range(steps):
            t = z.new_full((*z.shape[:-1], 1), j / steps)
            x = x + (self.denoise(z, d, t, x) - x) / (steps - j)
        return x.clamp(-1, 1)

    def correct(self, z, a, target, strength=0.55, regularization=0.05):
        """Damped projection using the local action-to-displacement Jacobian.

        For a row action vector the change is
        (d - prediction) (J J^T + lambda I)^-1 J.
        Operates only on the predictor, never on a simulator.
        """
        with torch.inference_mode(False), torch.enable_grad():
            q = a.detach().clone().requires_grad_(True)
            v, _ = self.predict(z.detach().clone(), q)
            jac = torch.stack(
                [
                    torch.autograd.grad(v[..., i].sum(), q, retain_graph=i == 0)[0].flatten(-2)
                    for i in range(2)
                ],
                -2,
            )
            err = target.detach().clone() - v.detach()
            mat = jac @ jac.transpose(-1, -2) + regularization * torch.eye(2, device=q.device)
            move = (torch.linalg.solve(mat, err[..., None]).transpose(-1, -2) @ jac).view_as(a)
            return (q.detach() + strength * move).clamp(-1, 1)


def motion_data(split, device):
    data = ROOT / f"ant_{split}"

    def read(name):
        return np.load(data / (name + ".npy"), mmap_mode="c")

    lens = read("ep_len")
    assert lens.min() == lens.max() == 402

    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    q = tensor(read("body"))
    v = tensor(read("vel"))
    x = torch.cat([q, v], -1)
    a = tensor(read("action"))
    # Body velocity provides a high-rate measurement of the displacement
    # used to calibrate the visual chart. Start and end are trapezoidal.
    xy = (
        F.pad(
            (
                v[:, :2].double().reshape(-1, 402, 2).cumsum(1)
                - 0.5 * v[:, :2].double().reshape(-1, 402, 2)
            )
            * 0.1,
            (0, 0),
        )
        .view(-1, 2)
        .float()
    )
    stride = torch.arange(10, device=device)

    def batch(bs):
        episode = torch.randint(len(lens), (bs,), device=device)
        s = torch.randint(392, (bs,), device=device) + 402 * episode
        return x[s], x[s + 10], a[s[:, None] + stride], xy[s + 10] - xy[s]

    return x, batch


def train(seed=0, steps=20000, bs=2048, device="cuda", lr=0.0015, width=384, out=None):
    import copy
    from time import monotonic

    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(3)
    t = monotonic()
    x, batch = motion_data("train", device)
    _, dev = motion_data("val", device)
    model = Gait(width=width).to(device)
    model.mean.copy_(x.mean(0))
    model.std.copy_(x.std(0).clamp_min(0.04))
    print(
        "parameters",
        sum(p.numel() for p in model.parameters()),
        "rows",
        len(x),
        "prep",
        monotonic() - t,
        flush=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=0.02, fused=device == "cuda")
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, steps, pct_start=0.08, cycle_momentum=False, final_div_factor=50
    )
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    params = list(model.parameters())
    shadow = list(ema.parameters())
    path = Path(out or f"models/gait_{seed}.pt")
    path.parent.mkdir(exist_ok=True, parents=True)
    log = []
    for i in range(steps):
        data = batch(bs)
        opt.zero_grad(set_to_none=True)
        loss, stats = model.loss(*data)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            torch._foreach_lerp_(shadow, params, max(0.01, 1 / (i + 1)))
        if i % 500 == 0 or i == steps - 1:
            with torch.no_grad():
                val = dev(4096)
                _, v = ema.loss(*val)
                s, g, u, d = val
                z = ema.encode(s)
                shift, goal = ema.predict(z, u)
                err = torch.linalg.norm(d - shift, dim=-1).mean().item()
                est = ema.sample(z, d, torch.randn_like(u) * 0.8)
                pred = ema.predict(z, est)[0]
                cycle = torch.linalg.norm(d - pred, dim=-1).mean().item()
            print(
                i,
                "train",
                stats.cpu().numpy().round(3),
                "val",
                v.cpu().numpy().round(3),
                f"motion {err:.4f}, cycle {cycle:.4f}, time {monotonic() - t:.1f}",
                flush=True,
            )
            log.append(
                dict(
                    step=i,
                    train=stats.tolist(),
                    val=v.tolist(),
                    motion=err,
                    cycle=cycle,
                    seconds=monotonic() - t,
                )
            )
            if i % 2000 == 0 or i == steps - 1:
                torch.save(
                    dict(
                        model=ema.state_dict(),
                        config=model.cfg,
                        seed=seed,
                        log=log,
                        steps=steps,
                        step=i,
                        bs=bs,
                        lr=lr,
                    ),
                    path.with_suffix(".tmp"),
                )
                path.with_suffix(".tmp").replace(path)


def load(path, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["step"] != data["steps"] - 1:
        raise ValueError("incomplete gait checkpoint")
    model = Gait(**data["config"])
    model.load_state_dict(data["model"])
    model.requires_grad_(False).eval().to(device)
    return model, data["seed"]


def save_map(path="models/ant_map.npz"):
    from .route import support

    x = np.load(ROOT / "ant_train" / "visual.npy")
    free = support(x)
    np.savez_compressed(path, free=free, calibration=np.load(ROOT / "ant_calibration.npy"))


class AntPolicy:
    def __init__(
        self,
        path,
        device="cpu",
        n=64,
        speed=0.98,
        lookahead=1.8,
        margin=0.75,
        strength=0.5,
        steps=6,
        seed=None,
        mapfile="models/ant_map.npz",
        direct=False,
    ):
        from .ant_vision import Floor
        from .evaluate import sha
        from .route import Routes

        self.device = device
        self.net, s = load(path, device)
        self.vision = Floor("cpu")
        with np.load(mapfile) as f:
            self.route = Routes(f["free"], 0.16, (-18.0, -18.0), margin=margin)
            self.align = f["calibration"]
        self.n = n
        self.direct = direct
        self.speed = speed
        self.lookahead = lookahead
        self.strength = strength
        self.steps = steps
        self.seed = s if seed is None else seed
        self.meta = dict(
            model="Visual Gait",
            direct=direct,
            seed=s,
            device=device,
            n=n,
            speed=speed,
            margin=margin,
            lookahead=lookahead,
            strength=strength,
            steps=steps,
            search_seed=self.seed,
            ckpt=sha(path),
            map_sha=sha(mapfile),
            parameters=sum(p.numel() for p in self.net.parameters()),
        )

    def __call__(self, obs):
        both = torch.as_tensor(np.concatenate((obs.current, obs.goal)))
        q, g = np.split((self.vision(both).numpy() - 0.7) @ self.align, 2)
        sub = (
            g
            if self.direct
            else np.stack(
                [
                    self.route.local(x, y, self.lookahead) if np.linalg.norm(x - y) > 1.15 else y
                    for x, y in zip(q, g)
                ]
            )
        )
        delta = torch.as_tensor(sub - q, device=self.device, dtype=torch.float32)
        x = torch.as_tensor(obs.body, device=self.device)
        direction = F.normalize(delta, dim=-1)
        speed = delta.norm(dim=-1, keepdim=True).clamp(max=self.speed)
        target = speed * direction
        b = len(x)
        z = self.net.encode(x).unsqueeze(1).expand(-1, self.n, -1)
        gen = torch.Generator().manual_seed(self.seed + obs.elapsed_steps * 33)
        noise = torch.randn(self.n, 10, 8, generator=gen).to(z) * 0.8
        noise[0] = 0.0
        tests = target[:, None] + torch.randn(self.n, 2, generator=gen).to(z) * 0.11
        tests[:, 0] = target
        act = self.net.sample(z, tests, noise[None].expand(b, -1, -1, -1), self.steps)
        if self.strength:
            act = self.net.correct(z, act, target[:, None], strength=self.strength)
        shift, v = self.net.predict(z, act)
        # Choose progress within the path posterior, penalizing losses
        # of body height and extreme out-of-distribution motion.
        future = v[..., :27] * self.net.std + self.net.mean
        distance = (shift - target[:, None]).square().sum(-1)
        unstable = F.relu(0.48 - future[..., 0]).square() + 0.15 * future[..., 2:4].square().sum(-1)
        outlier = F.relu(v[..., :27].abs() - 2.4).square().mean(-1)
        heading = (future[..., 13:15] * direction[:, None]).sum(-1)
        score = distance + 0.8 * unstable + 0.1 * outlier - 0.035 * heading
        idx = score.argmin(-1)
        return act[torch.arange(len(x), device=self.device), idx].cpu().numpy()
