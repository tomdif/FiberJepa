"""Fit a residual predictor of future arm embeddings from public R1Pro demos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .forecast import ARMS, commanded, encode, estimate, features, observe, response
from .response import SPLIT, cross, demonstrations

STEPS = 6000
HORIZON = 16
BATCH = 1024
SEED = 52810


def windows(d, steps, training):
    ep = d["episode"]
    eligible = (ep[steps:] == ep[:-steps]) & ((ep[:-steps] < SPLIT) == training)
    starts = np.flatnonzero(eligible & (d["frame"][:-steps] % steps == 0))
    return starts[:, None] + np.arange(steps + 1)


def gain(q, u, d):
    ep = d["episode"]
    valid = (ep[:-1] < SPLIT) & (ep[:-1] == ep[1:])
    x = (u[:-1] - q[:-1])[valid].astype(np.float64)
    y = np.diff(q, axis=0)[valid]
    weight = np.minimum(0.035 / np.maximum(np.abs(x), 1e-8), 1)
    return ((weight * x * y).sum(0) / (weight * x**2).sum(0)).clip(0.15, 0.85)


class Encoder(nn.Module):
    """Frozen link factors learned on training states by pose identification."""

    def __init__(self, model):
        super().__init__()
        self.register_buffer("axes", torch.Tensor(cross(model["axes"])))
        self.register_buffer("tool", torch.Tensor(model["tool"]))
        self.register_buffer("link", torch.Tensor(model["links"]))
        self.register_buffer("eye", torch.eye(3))

    def forward(self, q):
        k = self.axes
        angle = q[..., None, None]
        delta = self.eye + angle.sin() * k + (1 - angle.cos()) * (k @ k)
        r, p = self.eye, self.link[0]
        for i in range(10):
            r = r @ delta[:, i]
            p = p + (r @ self.link[i + 1])
        rot = (r @ self.tool).flatten(1)
        return torch.cat([p, rot * 0.08, q.sin() * 0.05, q.cos() * 0.05], -1)


def validation(arm, idx, weights, model, d):
    qs, u = observe(d["state"], arm), commanded(d["action"], arm)
    q = qs[idx[:, 0]]
    actions = u[idx[:, :-1]]
    target = encode(qs[idx[:, -1]], model)
    position = 17 if arm == "left" else 42
    tool = d["state"][idx[:, -1], position : position + 3]
    result = {"windows": len(q)}
    for name, guess in (
        ("persistence", q),
        ("command", actions[:, -1]),
        ("linear", estimate(q, actions, weights, arm, False)[:, -1]),
        ("fiber", estimate(q, actions, weights, arm)[:, -1]),
    ):
        z = encode(guess, model)
        mm = 1000 * np.linalg.norm(z[:, :3] - tool, axis=1)
        result[name] = dict(
            mean_mm=round(float(mm.mean()), 6),
            p50_p95_mm=np.percentile(mm, [50, 95]).round(6).tolist(),
            latent_rmse=round(float(np.mean((target - z) ** 2) ** 0.5), 10),
        )
    return result


def fit(arm, model, data, device):
    q = observe(data["state"], arm)
    u = commanded(data["action"], arm)
    a = gain(q, u, data)
    idx = windows(data, HORIZON, True)
    x0 = q[idx[:, 0]]
    actions = u[idx[:, :-1]]
    base = response(x0, actions, a)
    xx = features(x0, actions, base)
    y = q[idx[:, 1:]]
    tensors = [
        torch.as_tensor(v.reshape(-1, v.shape[-1]), device=device, dtype=torch.float32)
        for v in (xx, base, y)
    ]
    inputs, baseline, future = tensors
    model_z = Encoder(model).to(device)
    with torch.no_grad():
        targets = torch.cat([model_z(x) for x in future.split(16384)])
    reference = encode(y[0].astype(float), model)
    np.testing.assert_allclose(targets[:HORIZON].cpu().numpy(), reference, atol=1e-6)
    net = nn.Sequential(
        nn.Linear(50, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, 10)
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=8e-5)
    for step in range(STEPS):
        batch = torch.randint(len(inputs), (BATCH,), device=device)
        corrected = baseline[batch] + 0.01 * net(inputs[batch])
        z = model_z(corrected)
        loss = F.smooth_l1_loss(1000 * z, 1000 * targets[batch], beta=0.15)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step % 1000 == 0 or step == STEPS - 1:
            print(arm, step, float(loss.detach()), flush=True)
    weights = {f"{arm}_gain": a}
    for i, layer in enumerate(net[::2]):
        weights[f"{arm}_W{i}"] = layer.weight.detach().cpu().numpy().T.copy()
        weights[f"{arm}_b{i}"] = layer.bias.detach().cpu().numpy()
    check = estimate(x0[:4], actions[:4], weights, arm)
    with torch.no_grad():
        qs = baseline[: 4 * HORIZON] + 0.01 * net(inputs[: 4 * HORIZON])
    np.testing.assert_allclose(qs.cpu().numpy(), check.reshape(-1, 10), atol=2e-6)
    stats = dict(
        train_windows=len(idx),
        parameters=sum(v.numel() for v in net.parameters()),
        gains=a.round(6).tolist(),
    )
    for steps in (1, HORIZON, 32):
        stats[str(steps)] = validation(arm, windows(data, steps, False), weights, model, data)
    return weights, stats


def train(args):
    model = json.loads(args.geometry.read_text())
    data = demonstrations(args.root)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    weights = {}
    stats = dict(seed=SEED, steps=STEPS, horizon=HORIZON, batch=BATCH, fit_episodes=SPLIT)
    for arm in ARMS:
        w, stats[arm] = fit(arm, model[arm], data, args.device)
        weights.update(w)
        print(arm, stats[arm]["16"], flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez(args.out / "forecast.npz", **weights)
    (args.out / "errors.json").write_text(json.dumps(stats, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("demos"))
    parser.add_argument("--geometry", type=Path, default=Path("models/behavior/response.json"))
    parser.add_argument("--out", type=Path, default=Path("models/behavior"))
    parser.add_argument("--device", default="cuda")
    train(parser.parse_args())
