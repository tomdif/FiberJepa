"""When is adapting to a contact history better than trusting nominal grip?

Fit a small risk estimator on *visual motion errors*, without coefficients or
impulse targets. A fixed 17-dimensional summary represents the history of a
real trajectory. A single blend applies to every forecast at that decision.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments.transfer.records import require, sha

from .data import LEARN, OUT, ROOT, pack, read_groups, sequence, teacher
from .fit import restore
from .model import MEMORY, advance, normalize
from .probe import residual

AT = tuple(range(1, 18, 2))
HORIZON = 4
OPTIONS = (0.0, 0.5, 1.0)
TARGET = Path("models/grip-risk")
MODES = ("visual", "shear")


class Risk(nn.Module):
    """Predict risk relative to keeping the original correction strength."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(MEMORY + 1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 3)
        )
        self.register_buffer("levels", torch.tensor(OPTIONS))

    def forward(self, features):
        response = self.net(features)
        return response - response.mean(-1, keepdim=True)

    def choose(self, features, rule):
        available = (features[..., -1:] > 0.0).float()
        if rule == "after":
            return available
        r = self(features)
        if rule == "hard":
            value = self.levels[r.argmin(-1, keepdim=True)]
        elif rule == "soft":
            value = ((-r / 0.035).softmax(-1) * self.levels).sum(-1, keepdim=True)
        elif rule == "confident":
            value = ((r[..., 0:1] - r[..., 2:3] - 0.005) / 0.065).clamp(0, 1)
        else:
            raise ValueError(rule)
        return value * available


def features(total):
    return torch.cat((normalize(total), torch.log1p(total[..., -1:])), dim=-1)


@torch.no_grad()
def labels(base, net, states, actions, cache):
    # Prefix through observation t includes only actions 0 to t-1.
    incr, _ = net.memory(cache["f"], cache["discrepancy"], cache["weight"])
    obs = features(incr.cumsum(1)[:, [t - 1 for t in AT]]).flatten(0, 1)
    x = states[:, AT, :].flatten(0, 1)
    # Compare three fixed strengths using the exact same recorded actions.
    candidate = []
    for strength in OPTIONS:
        y = x
        costs = []
        for t in range(HORIZON):
            ids = [j + t for j in AT]
            u = actions[:, ids].flatten(0, 1)
            if strength == 0:
                y, _ = base.step(y, u)
            else:
                y, _, _ = advance(net, base, y, u, obs[:, :MEMORY], strength)
            target = states[:, [j + 1 for j in ids]].flatten(0, 1)
            costs.append(torch.log1p(residual(y, target)[:, 0]))
        candidate.append(torch.stack(costs, 1).mean(1))
    costs = torch.stack(candidate, -1)
    return obs, costs - costs.mean(-1, keepdim=True)


def collect(base, nets, directory, indices, device):
    records = {k: [] for k in nets}
    tic = time.monotonic()
    for i, batch in enumerate(read_groups(indices, directory)):
        states, actions, load, mu = sequence(*batch, device)
        p = pack(base, states, actions, load, mu)
        for tag, net in nets.items():
            x, err = labels(base, net, states, actions, p)
            records[tag].append(torch.cat([x, err], -1))
        if i % 10 == 0:
            print("Practice blocks", i + 1, "elapsed", round(time.monotonic() - tic, 2), flush=True)
    return {k: torch.cat(rows, 0) for k, rows in records.items()}


def fit(x, seed, steps, batch=4096):
    torch.manual_seed(seed)
    net = Risk().train().to(x.device)
    x = x[x[:, MEMORY] > 0]
    require(len(x) > 0 and torch.isfinite(x).all(), "No contact samples")
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, fused=x.is_cuda)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.002, steps, cycle_momentum=False)
    curve = []
    total = torch.zeros((), device=x.device)
    tic = time.monotonic()
    for j in range(steps):
        a = x[torch.randint(len(x), (batch,), device=x.device)]
        estimate = net(a[:, : MEMORY + 1])
        error = F.mse_loss(estimate, a[:, MEMORY + 1 :])
        opt.zero_grad(set_to_none=True)
        error.backward()
        opt.step()
        schedule.step()
        total += error.detach()
        if (j + 1) % 1000 == 0 or j + 1 == steps:
            require(torch.isfinite(total), "Divergence")
            curve.append([j + 1, float(total) / (j + 1)])
            print(j + 1, curve[-1][1], round(time.monotonic() - tic, 2), flush=True)
    return net.cpu().state_dict(), curve, len(x)


def load(path, mode, device, source=OUT):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    require(ck["mode"] == mode and ck["curve"][-1][0] == ck["steps"], "Invalid risk fit")
    require(ck["model_sha"] == sha(source / f"{mode}_0.pt"), "Unexpected grip model")
    net = Risk()
    net.load_state_dict(ck["model"], strict=True)
    return net.eval().requires_grad_(False).to(device)


def run(directory, source, out, steps, groups, device):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if out == TARGET:
        require(steps == 6000 and groups == len(LEARN), "Choose a preview folder")
    out.mkdir(exist_ok=True, parents=True)
    nets = {tag: restore(source / f"{tag}_0.pt", device, tag) for tag in MODES}
    indices = LEARN[:groups]
    bank = collect(teacher(device), nets, directory, indices, device)
    for tag, data in bank.items():
        path = out / f"{tag}_0.pt"
        require(not path.exists(), str(path))
        print(tag, len(data), flush=True)
        weights, curve, n = fit(data, 0, steps)
        with path.with_suffix(".part").open("xb") as f:
            torch.save(
                dict(
                    model=weights,
                    curve=curve,
                    mode=tag,
                    steps=steps,
                    seed=0,
                    count=n,
                    groups=list(indices),
                    code=sha(__file__),
                    model_sha=sha(source / f"{tag}_0.pt"),
                    data=sha(directory / "index.json"),
                ),
                f,
            )
        path.with_suffix(".part").replace(path)
        load(path, tag, "cpu", source)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("--directory", type=Path, default=ROOT)
    c.add_argument("--source", type=Path, default=OUT)
    c.add_argument("--out", type=Path, default=TARGET)
    c.add_argument("--steps", type=int, default=6000)
    c.add_argument(
        "--groups", type=int, choices=range(1, len(LEARN) + 1), default=len(LEARN), metavar="N"
    )
    c.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    run(**vars(c.parse_args()))
