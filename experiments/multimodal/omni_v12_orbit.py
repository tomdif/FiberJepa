"""Predict visual transitions and inverse action distributions in a moving frame.

Self and object coordinates use the same action-linked visual basis. A common
rotation or translation of the scene cancels from the inverse map. Prior
commands are transported into today's basis. The flow head gives several
possible routes around an object rather than their average.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import omni_v12_polar as polar
from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import atomic_save
from .omni_v12_cycle import read
from .omni_v12_polar import POLAR, STATES


def basis(z):
    c, s = z[..., 4], z[..., 5]
    return torch.stack([c, -s, s, c], -1).reshape(*z.shape[:-1], 2, 2)


def rotate(u, R):
    return torch.bmm(u, R)


def local(z, g, R):
    return rotate(
        torch.stack([z[:, 0:2] - z[:, 2:4], g[:, 2:4] - z[:, 2:4], g[:, 4:6], g[:, :2] - g[:, 2:4]], 1), R
    )


def current(p, h):
    r = p[:, 0] / 16
    return torch.cat(
        [r, r.square(), r[:, :1] * r[:, 1:], torch.linalg.norm(r, dim=-1, keepdim=True), h.flatten(1)], 1
    )


def target(p, include):
    delta = p[:, 1] / 16
    length = torch.linalg.norm(delta, dim=1, keepdim=True)
    return torch.cat(
        [delta, length, delta / length.clamp_min(0.12), p[:, 2], p[:, 3] / 16 * include, include], 1
    )


def block(di, do, width=256):
    return nn.Sequential(
        nn.Linear(di, width),
        nn.LayerNorm(width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.LayerNorm(width),
        nn.SiLU(),
        nn.Linear(width, do),
    )


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = block(12, 128)
        self.destination = block(138, 128)
        self.mean = block(128, 12)
        self.velocity = block(141, 12)
        self.predict = block(140, 18)

    def direct(self, now, goal):
        h = self.features(now)
        return self.destination(torch.cat([h, goal], 1)), h


def examples(data, n, weight, far):
    z, u, indices, remain = data
    device = z.device
    i = indices[torch.randint(len(indices), (n,), device=device)]
    left = remain[i]
    gap = 6 + (torch.rand(n, device=device) * (left.clamp_max(far) - 5)).long()
    gap = torch.where(torch.rand(n, device=device) < 0.35, left.clamp_max(25), gap)
    g = z[i + gap]
    x = z[i]
    R = basis(x)
    h = rotate(u[i[:, None] + torch.arange(-3, 0, device=device)], R) * 5
    h *= torch.rand(n, 1, 1, device=device) > 0.45
    include = (torch.rand(n, 1, device=device) < weight).float()
    include *= g[:, 7:] > 350
    p = local(x, g, R)
    obs = current(p, h)
    goal = target(p, include)
    y = rotate(u[i[:, None] + torch.arange(6, device=device)], R).flatten(1) * 5
    pred = []
    for k in [2, 4, 6]:
        f = z[i + k]
        d = rotate(torch.stack([f[:, :2] - x[:, :2], f[:, 2:4] - x[:, 2:4], f[:, 4:6]], 1), R)
        pred.append(torch.cat([d[:, 0] / 6, d[:, 1] / 2, (d[:, 2] - d.new_tensor([[1, 0]])) * 6], 1))
    return obs, goal, y, torch.cat(pred, 1)


def replay(device, path):
    record = read(POLAR / "moments.json")
    if (
        file_digest(path) != record["sha256"]
        or file_digest(Path(polar.__file__)) != record["spec"]["encoder"]
    ):
        raise ValueError("Unregistered observation stream")
    data = np.load(path)
    n = data["lengths"]
    x = data["z"]
    t = np.arange(len(x))
    end = n.cumsum()
    idx = np.searchsorted(end, t, side="right")
    left = end[idx] - t - 1
    starts = t - (end - n)[idx]
    # Exclude incomplete images and episodes shorter than a chunk. No crossing
    # an episode boundary, including in the history.
    ok = (starts >= 3) & (left >= 6) & (x[:, 7] > 350) & (x[:, 6] > 275) & (x[:, 6] < 380)
    ids = np.flatnonzero(ok)
    ids = ids[np.all(x[ids[:, None] + np.arange(1, 7), 7] > 350, 1)]
    return tuple(torch.from_numpy(a).to(device) for a in [x, data["actions"], ids, left])


def train(a):
    torch.manual_seed(a.seed)
    device = "cuda"
    data = replay(device, STATES)
    agent = Body().to(device)
    opt = torch.optim.AdamW(agent.parameters(), lr=0.0007, weight_decay=0.006, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, 0.00005)
    meta = dict(
        args=vars(a),
        source=file_digest(Path(__file__)),
        inputs=file_digest(STATES),
        params=sum(p.numel() for p in agent.parameters()),
        windows=len(data[2]),
    )
    out = POLAR / a.name
    out.mkdir(exist_ok=True, parents=True)
    if (out / "config.json").exists() and read(out / "config.json") != meta:
        raise ValueError("changed setup")
    if (out / "done.json").exists():
        return
    save_json(out / "config.json", meta)
    print(meta, flush=True)
    for it in range(1, a.steps + 1):
        now, goal, y, future = examples(data, a.batch, a.include, a.far)
        h, enc = agent.direct(now, goal)
        pred = agent.predict(torch.cat([enc, y], 1))
        means = agent.mean(h)
        direct = F.smooth_l1_loss(means, y, beta=0.45)
        visual = F.smooth_l1_loss(pred, future, beta=0.25)
        t = torch.rand(len(y), 1, device=device)
        noise = torch.randn_like(y)
        mixed = (1 - t) * noise + t * y
        direction = agent.velocity(torch.cat([h, t, mixed], 1))
        flow = F.mse_loss(direction, y - noise)
        loss = direct + a.predict * visual + 0.5 * flow
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
        opt.step()
        schedule.step()
        if it % 500 == 0:
            print(
                it,
                "mae",
                round((means - y).abs().mean().item() / 5, 4),
                "forward",
                round(visual.item(), 4),
                "flow",
                round(flow.item(), 4),
                flush=True,
            )
    dest = out / "weights.pt"
    atomic_save(dest, dict(state=agent.state_dict(), spec=meta))
    save_json(out / "done.json", dict(sha=file_digest(dest), source=file_digest(Path(__file__))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="moving_s0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--far", type=int, default=75)
    p.add_argument("--predict", type=float, default=0.65)
    p.add_argument("--include", type=float, default=0.55)
    p.add_argument("--steps", type=int, default=8500)
    p.add_argument("--batch", type=int, default=768)
    train(p.parse_args())
