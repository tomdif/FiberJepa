"""An independent action-conditioned predictor of contact effects for PushT.

The first model proposes short listed paths using the free response of
the pusher. This model verifies their effects under a separate, structured
image representation. The visual chart is the optical chart used in Push.
The silhouette geometry and camera bounds are task-specific priors.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .anchor import fit_kernel
from .data import Archive
from .push import frame_loss, local, mlp, rot


def distance(p):
    """Distances from the pusher center to the T bar and stem, in the T frame."""
    x, y = p.unbind(-1)
    u = torch.stack([x.abs() - 26.25, x.abs() - 6.56], -1)
    v = torch.stack([(y + 11.25).abs() - 6.56, (y - 14.96).abs() - 19.69], -1)
    h = torch.stack([u, v], -1)
    return (F.relu(h).square().sum(-1) + 0.04).sqrt() + torch.maximum(u, v).clamp(max=0) - 6.56


class Contact(nn.Module):
    def __init__(self, width=192, dim=32):
        super().__init__()
        self.cfg = dict(width=width, dim=dim)
        self.register_buffer("kernel", torch.zeros(3, 2, 2))
        self.register_buffer(
            "corners",
            torch.tensor(
                [
                    [-26.25, -17.81],
                    [26.25, -17.81],
                    [-26.25, -4.69],
                    [26.25, -4.69],
                    [-6.56, 34.69],
                    [6.56, 34.69],
                ]
            ),
        )
        self.register_buffer("freq", torch.tensor([0.065, 0.135, 0.278, 0.54]))
        self.encoder = nn.Sequential(nn.Linear(34, 80), nn.SiLU(), nn.Linear(80, dim))
        self.motion = mlp(34 + dim + 14, width, dim + 3, 3)

    def signals(self, z):
        r = local(z[..., :2] - z[..., 2:4], z[..., 4:6])
        wall = z[..., None, 2:4] + rot(self.corners, z[..., None, 4:6])
        gap = 111.5 - (wall - 111.5).abs()
        gap = gap.amin(-1)
        loc = local(z[..., 2:4] - 111.5, z[..., 4:6])
        d = distance(r)
        x = torch.cat(
            (
                r / 26.0,
                d.clamp(-6, 15) / 5.0,
                loc / 112.0,
                (16 - gap).clamp(0, 32) / 14.0,
                (6 - gap).clamp(0, 32) / 6.0,
            ),
            -1,
        )
        phi = (r[..., None] * self.freq).flatten(-2)
        return torch.cat((x, phi.cos(), phi.sin()), -1), d

    def advance(self, z, q, u, prev):
        inputs, d0 = self.signals(z)
        angle = z[..., 4:6]
        r = local(q - z[..., 2:4], angle)
        d1 = distance(r)
        move = local(q - z[..., :2], angle)
        act = local(u, angle)
        speed = local(prev[..., :2], angle)
        dyn = torch.cat(
            (
                move / 6.0,
                act * 3.5,
                speed / 4.0,
                prev[..., 2:] / 0.12,
                speed.norm(dim=-1, keepdim=True) / 6.0,
                d1.clamp(-7, 15) / 5.0,
                (d1 - d0) / 6.0,
                (2.0 - d1).clamp(0, 10) / 4.0,
            ),
            -1,
        )
        code = self.encoder(inputs)
        response = self.motion(torch.cat((inputs, code, dyn), -1))
        # The learned object residual vanishes outside a local interaction
        # neighborhood. A short carry term lets the response persist after contact.
        nearby = torch.minimum(d0, d1).amin(-1, keepdim=True)
        gate = ((10.0 - nearby) * 0.14).clamp(0.0, 1.0)
        last = prev[..., :2].square().sum(-1, keepdim=True)
        gate = torch.maximum(gate, (last / 4.0).detach().clamp(0.0, 0.8))
        y = response[..., :3].float() * gate
        da = y[..., 2] * 0.10
        motion = rot(3.0 * y[..., :2], angle)
        out = torch.cat(
            (q, z[..., 2:4] + motion, rot(angle, torch.stack((da.cos(), da.sin()), -1))), -1
        )
        return out, torch.cat((motion, da.unsqueeze(-1)), -1), code + response[..., 3:]

    def anchors(self, z, hist, a):
        h = torch.cat((hist[..., -2:, :], a), -2)
        moves = (
            h[..., 2:, :] @ self.kernel[0]
            + h[..., 1:-1, :] @ self.kernel[1]
            + h[..., :-2, :] @ self.kernel[2]
        )
        return z[..., None, :2] + moves.cumsum(-2)

    def rollout(self, z, hist, a, training=False):
        q = self.anchors(z, hist, a)
        cur = z
        prev = z.new_zeros(*z.shape[:-1], 3)
        stack = []
        pred = []
        for j in range(a.shape[-2]):
            cur, prev, code = self.advance(cur, q[..., j, :], a[..., j, :], prev)
            if training:
                stack.append(cur)
                pred.append(code)
        if training:
            return torch.stack(stack, -2), torch.stack(pred, -2)
        return cur

    def loss(self, y, hist, a, match=True):
        forecast, codes = self.rollout(y[:, 0], hist, a, True)
        target = y[:, 1:]
        pos, angle = frame_loss(forecast, target)
        dy = forecast[..., 2:4] - target[..., 2:4]
        metric = (dy.square().sum(-1) * 0.55 + pos * 0.45 + 520 * angle + 0.04).sqrt()
        norm = (torch.arange(a.shape[1], device=a.device) + 1).float().sqrt()
        step = (metric / norm).mean()
        x = self.encoder(self.signals(target)[0]).float()
        err = F.smooth_l1_loss(codes.float(), x, beta=0.1)
        spread = x.flatten(0, 1).std(0)
        reg = F.relu(0.45 - spread).mean()
        final = metric[:, -1].mean()
        obj = step + 0.12 * final + 0.055 * reg
        if match:
            obj = obj + 0.4 * err
        return obj, torch.stack([obj, step, final, err, reg, angle[:, -1].mean()]).detach()


def training_data(device):
    tokens = np.load("data/pusht.full.npy")
    with Archive("pusht", prefix=len(tokens)) as archive:
        e = archive.episodes
        act = archive.act
    ok = np.isfinite(tokens).all(1)
    bad = np.r_[0, (~ok).cumsum()]

    def rows(split):
        r = e.windows(25, history=2, split=split)
        return r[bad[r] == bad[r + 26]]

    tr = rows("train")
    va = rows("val")
    close = np.linalg.norm(tokens[tr, :2] - tokens[tr, 2:4], axis=-1) < 43.0
    z = tokens[:, 2:4]
    angle = tokens[:, 4:6]
    near_wall = np.max(np.abs(z[tr] - 111.5), 1) > 75.0
    hard = (
        np.linalg.norm(z[tr + 25] - z[tr], axis=1)
        + 24 * np.linalg.norm(angle[tr + 25] - angle[tr], axis=1)
        > 32.0
    )
    k = fit_kernel(tokens[:, :2], act, e.windows(1, 2))
    data = [tokens, act, k, tr, tr[close], tr[near_wall | hard], va]
    return [torch.as_tensor(x, device=device) for x in data]


def load_contact(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["step"] != ck["steps"] - 1:
        raise ValueError("incomplete checkpoint")
    model = Contact(**ck["config"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval().requires_grad_(False)
