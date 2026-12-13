"""Predict a decision score and, optionally, a compressed set of nearby outcomes."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from experiments.transfer.records import require

DIM = 12
THRESHOLDS = (0.01, 0.35, 0.55, 0.65, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99)
MODES = ("direct", "point", "field")
SNAPSHOTS = (6, 12, 24, 48)
WIDTH = 64


def encode(y, w, mode):
    """Only for fitting. Each entry of y is an outcome of one actual proposal."""
    require(y.ndim == 2 and w.shape == (*y.shape, 9, y.shape[1]), "Profile dimensions")
    require(mode in MODES, "Prediction objective")
    if mode == "direct":
        return y.new_zeros((*y.shape, DIM))
    ordered = (y[..., None] >= y.new_tensor(THRESHOLDS)).float()
    if mode == "point":
        return ordered
    return (w @ ordered[:, None]).flatten(2)


def projection(raw):
    """Standardized, stop-gradient, fitted target subspace. Never fit on held-out rows."""
    a = raw.detach().double().flatten(0, 1)
    center = a.mean(0)
    z = a - center
    vals, vec = torch.linalg.eigh(z.T @ z / len(z))
    vec = vec[:, -DIM:].flip(1)
    sd = vals[-DIM:].flip(0).clamp_min(0).sqrt()
    # Fix signs by the largest absolute loading. The rotation inside any
    # repeated zero eigenspace has no effect on projected observations.
    sign = vec[vec.abs().argmax(0), torch.arange(DIM)].sign()
    basis = vec * sign
    scale = sd.clamp_min(0.12)
    target = (((z @ basis) / scale).clamp(-5, 5)).reshape(*raw.shape[:2], DIM).float()
    return target, dict(center=center, basis=basis, scale=scale)


class Corrector(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.register_buffer("mu", torch.zeros(features))
        self.register_buffer("sd", torch.ones(features))
        self.start = nn.Sequential(nn.Linear(features, WIDTH), nn.LayerNorm(WIDTH), nn.GELU())
        self.body = nn.Sequential(
            nn.Linear(WIDTH * 2, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.GELU()
        )
        self.score = nn.Linear(WIDTH, 1, bias=False)
        self.profile = nn.Linear(WIDTH, DIM)
        nn.init.zeros_(self.score.weight)

    def calibrate(self, x):
        self.mu.copy_(x.mean((0, 1)))
        self.sd.copy_(x.std((0, 1), unbiased=False).clamp_min(0.0001))

    def forward(self, x, n):
        require(x.shape[:2] == n.shape and n.shape[1] > 1, "Bank shape")
        z = self.start(((x - self.mu) / self.sd).clamp(-6, 6))
        near = (25 * n).softmax(1)
        base = (near[..., None] * z).sum(1, keepdim=True)
        h = z + self.body(torch.cat((z, z - base), -1))
        return 0.2 * self.score(h).squeeze(-1).tanh(), self.profile(h)


def loss(net, x, n, y, z, weight):
    delta, p = net(x, n)
    corrected = n + delta
    gap = (n.max(1, keepdim=True).values - n).detach()
    prob = 0.10 + 0.90 * torch.exp(-12 * gap)
    target = y - n
    # Ignore the part of each scene's common bias that cannot change rank.
    bias = ((delta - target) * prob).sum(-1, keepdim=True) / prob.sum(-1, keepdim=True)
    fit = F.smooth_l1_loss(delta - bias, target, reduction="none", beta=0.05)
    regression = (prob * fit).sum() / prob.sum()
    truth = y[:, :, None] - y[:, None, :]
    difference = corrected[:, :, None] - corrected[:, None, :]
    active = prob[:, :, None] * prob[:, None, :] * (truth.abs() > 0.005)
    ranking = (
        F.softplus(-truth.sign() * difference / 0.05) * active
    ).sum() / active.sum().clamp_min(1)
    auxiliary = F.smooth_l1_loss(p, z, beta=0.5)
    return regression + 0.06 * ranking + 0.15 * delta.square().mean() + weight * auxiliary


def train(x, n, y, w, mode, seed, epochs=SNAPSHOTS, coefficient=0.08):
    require(
        x.shape[:2] == y.shape == n.shape
        and tuple(epochs) == tuple(sorted(set(epochs)))
        and min(epochs) > 0,
        "Training plan",
    )
    torch.manual_seed(seed)
    model = Corrector(x.shape[-1])
    model.calibrate(x)
    z, teacher = projection(encode(y, w, mode))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
    generator = torch.Generator().manual_seed(seed + 1593)
    results = {}
    for epoch in range(1, max(epochs) + 1):
        for ids in torch.randperm(len(n), generator=generator).split(32):
            objective = loss(
                model, x[ids], n[ids], y[ids], z[ids], 0.0 if mode == "direct" else coefficient
            )
            opt.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        if epoch in epochs:
            results[epoch] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return results, teacher


@torch.no_grad()
def predict(state, x, n):
    net = Corrector(x.shape[-1])
    net.load_state_dict(state, strict=True)
    delta = net.eval()(x, n)[0]
    require(torch.isfinite(delta).all() and delta.abs().max() <= 0.20001, "Correction bounds")
    return delta


def choose(n, delta, alpha, margin):
    score = n + alpha * delta
    first = n.argmax(1, keepdim=True)
    candidate = score.argmax(1, keepdim=True)
    better = (score.gather(1, candidate) - score.gather(1, first)) > margin + 1e-8
    return torch.where(better, candidate, first).squeeze(1)
