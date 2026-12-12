"""Infer a hidden pusher from the motion of the T and the visible pusher.

The conditional distribution is trained on complete image pairs, with
occasional missing positions inferred from earlier visible frames. At
inference it is conditioned on which points could be beyond the camera.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .anchor import fit_kernel
from .data import Archive
from .push import local


def support(step=3.0, extent=68.0):
    """A uniform quadrature over the portion of the plane outside the camera."""
    x = np.arange(-extent, 224 + extent, step, dtype=np.float32)
    xy = np.stack(np.meshgrid(x, x), -1).reshape(-1, 2)
    return xy[np.abs(xy - 111.5).max(1) >= 117.0]


class Hidden(nn.Module):
    def __init__(self, width=192, k=12):
        super().__init__()
        self.cfg = dict(width=width, k=k)
        self.mix = nn.Sequential(
            nn.Linear(20, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, k * 6),
        )
        self.register_buffer("flip", torch.tensor([-1.0, 1.0]))

    def features(self, z, g, hist, start, visible, mirror):
        def use(x):
            return torch.where(start, x[:, 1], x[:, 0])

        t = z[:, 4:]

        def transform(v):
            return local(v, t) * mirror

        other = use(torch.stack([z[:, :2] - z[:, 2:4], g[:, :2] - g[:, 2:4]], 1))
        q = transform(other) * visible
        d = transform(g[:, 2:4] - z[:, 2:4])
        ang = local(g[:, 4:], t)
        ang = torch.stack([ang[:, 0], ang[:, 1] * mirror[:, 0]], -1)
        past = local(hist, t[:, None]) * mirror[:, None]
        pos = transform(z[:, 2:4] - 111.5)
        return torch.cat(
            [q / 64.0, d / 40.0, ang, 4 * past.flatten(1), visible, start, pos / 90.0], -1
        )

    def params(self, x):
        y = self.mix(x).view(len(x), -1, 6).float()
        w = y[..., 0].log_softmax(-1)
        mu = y[..., 1:3] * 50
        std = y[..., 3:5].clamp(-4, 2).exp() * 24 + 1.5
        rho = 0.985 * y[..., 5].tanh()
        return w, mu, std, rho

    @staticmethod
    def density(pt, params):
        w, mu, s, rho = params
        u, v = ((pt[..., None, :] - mu[:, None]) / s[:, None]).unbind(-1)
        left = 1.0 - rho.square()
        k = w - s.log().sum(-1) - 0.5 * left.log() - math.log(2 * math.pi)
        score = -0.5 * (u.square() + (v - u * rho[:, None]).square() / left[:, None])
        return torch.logsumexp(k[:, None] + score, -1)

    def objective(self, z, g, hist, start, aug):
        n = len(z)

        def u():
            return torch.rand(n, 1, device=z.device)

        if aug:
            visible = u() > 0.085
            hist = hist * (u() > 0.20)[..., None]
            mirror = torch.where(u() < 0.5, self.flip, 1.0)
        else:
            visible = torch.ones_like(start)
            mirror = torch.ones_like(z[:, :2])
        x = self.features(z, g, hist, start, visible, mirror)
        q = torch.where(start, z[:, :2] - z[:, 2:4], g[:, :2] - g[:, 2:4])
        truth = local(q, z[:, 4:]) * mirror
        return -self.density(truth[:, None], self.params(x)).mean()

    def distribution(self, z, g, hist, grid, start=False):
        """Inputs are image tokens with one or both missing pusher centers."""

        def tensor(x):
            return torch.as_tensor(x, device=self.flip.device, dtype=torch.float32)

        xyz = tensor(np.stack([z, g]))
        visible = torch.isfinite(xyz[1 if start else 0, 0]).reshape(1, 1)
        z, g = xyz.nan_to_num().unsqueeze(1).unbind(0)
        q = tensor(grid) - (z if start else g)[:, 2:4]
        v = local(q, z[:, 4:])
        prob = []
        for mirror in (torch.ones_like(self.flip), self.flip):
            x = self.features(
                z, g, tensor(hist)[None], torch.full_like(visible, start), visible, mirror[None]
            )
            prob.append(self.density((v * mirror)[None], self.params(x))[0])
        return torch.logsumexp(torch.stack(prob), 0).softmax(0).cpu().numpy()


def dataset(device):
    z = np.load("data/pusht.full.npy").copy()
    with Archive("pusht", prefix=len(z)) as db:
        ep = db.episodes
        a = db.act
    kernel = fit_kernel(z[:, :2], a, ep.windows(1, history=2))
    good = np.isfinite(z).all(1) & (np.max(np.abs(z[:, :2] - 111.5), axis=1) < 101.0)
    last = np.maximum.accumulate(np.where(good, np.arange(len(z)), -1))
    # Extrapolate only within a training episode and only for a cropped
    # center. Neither simulator labels nor other splits are read for targets.
    train = ep.train_mask[ep.ep]
    valid = train & (~good) & (last >= 0) & (ep.ep == ep.ep[last]) & (ep.st[last] >= 2)
    r = np.flatnonzero(valid)
    lag = last[r]
    delta = sum(np.roll(a, j, axis=0) @ k for j, k in enumerate(kernel))
    path = np.vstack([np.zeros((1, 2)), np.cumsum(delta, axis=0, dtype=np.float64)])
    z[r, :2] = z[lag, :2] + path[r] - path[lag]

    def candidates(split):
        row = ep.windows(25, history=5, split=split)
        return row[np.isfinite(z[row]).all(1) & np.isfinite(z[row + 25]).all(1)]

    rows = candidates("train")
    val = candidates("val")
    assert np.all(train[rows]) and not np.any(train[val])
    return [torch.as_tensor(arr, device=device) for arr in (z, a, rows, val)]


def load_hidden(file, device="cpu"):
    ck = torch.load(file, weights_only=True, map_location="cpu")
    assert ck["step"] + 1 == ck["steps"]
    obj = Hidden(**ck["config"])
    obj.load_state_dict(ck["model"])
    return obj.to(device).eval().requires_grad_(False)
