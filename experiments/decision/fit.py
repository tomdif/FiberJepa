"""Cross-fit an order-invariant selector without seeing confirmation data."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.transfer.records import require

from .signals import VIEWS, commands, inputs, profile
from .source import HOME, dataset, fitting

STEPS = 450
BATCH = 24
MODES = ("direct", "region")


class Selector(nn.Module):
    def __init__(self, width, hidden=64):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("sd", torch.ones(width))
        self.block = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 36),
        )
        self.readout = nn.Sequential(nn.Linear(36, 24), nn.SiLU(), nn.Linear(24, 1))

    @torch.no_grad()
    def calibrate(self, x):
        sd, mean = torch.std_mean(x, dim=(0, 1))
        self.mean.copy_(mean)
        self.sd.copy_(sd.clamp_min(0.015))

    def forward(self, x):
        latent = self.block(((x - self.mean) / self.sd).clamp(-5.0, 5.0))
        return self.readout(latent).squeeze(-1), latent


def objective(logits, latent, y, local, weight):
    # Classify all executions, with extra resolution among the close calls
    # where a difference in score changes which action is taken.
    direct = F.binary_cross_entropy_with_logits(logits, y)
    chosen = logits.softmax(-1)
    regret = (chosen * (1.0 - y)).sum(-1).mean()
    local_loss = F.binary_cross_entropy_with_logits(latent, local)
    return direct + 0.45 * regret + weight * local_loss


def train(x, y, target, seed, mode, steps=STEPS):
    if mode not in MODES:
        raise ValueError("Unknown fit")
    torch.manual_seed(seed)
    model = Selector(x.shape[-1])
    model.calibrate(x)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.012)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.002, steps, cycle_momentum=False)
    draws = torch.randint(len(x), (steps, BATCH))
    history = []
    total = 0.0
    for j, idx in enumerate(draws):
        vals = model(x[idx])
        loss = objective(*vals, y[idx], target[idx], 1.25 if mode == "region" else 0.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        schedule.step()
        total += float(loss.detach())
        if (j + 1) % 150 == 0 or j + 1 == steps:
            require(np.isfinite(total), "Optimization")
            history.append((j + 1, total / (j + 1)))
    return model.eval(), history


def material(x):
    return {
        k: torch.as_tensor(q, dtype=torch.float32)
        for k, q in x.items()
        if k not in ("candidate_ids", "episode_ids", "start_ids")
    }


def development(root):
    with dataset(root) as a:
        x, y, cal = fitting(a)
    # Drop the calibration group completely before any cross-fold fitting.
    return {k: q[~cal] for k, q in x.items()}, torch.from_numpy(y[~cal]).float()


def folds():
    # Fixed partition at source level. Every complete candidate bank is indivisible.
    return np.random.default_rng(839103).permutation(448).reshape(8, 56)


def measure(s, y):
    top = s.argmax(-1)
    rows = torch.arange(len(y))
    won = y[rows, top]
    return int(won.sum()), int(y.gather(1, s.topk(3).indices).amax(1).sum())


def cv(root, views, modes, steps, folder):
    start = time.perf_counter()
    x, y = development(root)
    require(len(np.unique(x["episode_ids"])) == len(y), "Source identity")
    t = material(x)
    neighbors = profile(t, y)
    if views == ["bare"]:
        neighbors.zero_()
    results = {"base": -t["base_scores"], "median": -commands(t["candidate_actions"])[2]}
    features = {view: inputs(t, view) for view in views}
    for tag, q in results.items():
        print(tag, measure(q, y))
    for view, feat in features.items():
        for mode in modes:
            if view == "bare" and mode != "direct":
                continue
            scores = y.new_full(y.shape, torch.nan)
            for hold in folds():
                ok = torch.ones(len(y), dtype=torch.bool)
                ok[hold] = False
                model, _ = train(feat[ok], y[ok], neighbors[ok], 11817, mode, steps)
                with torch.no_grad():
                    scores[hold] = model(feat[hold])[0]
            require(torch.isfinite(scores).all(), "Fold coverage")
            tag = view + "_" + mode
            print(
                tag,
                feat.shape[-1],
                measure(scores, y),
                round(time.perf_counter() - start, 1),
                flush=True,
            )
            results[tag] = scores
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "cv.npz", **{k: v.numpy() for k, v in results.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=HOME)
    cli.add_argument("--views", nargs="+", choices=VIEWS, default=VIEWS)
    cli.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    cli.add_argument("--steps", type=int, default=STEPS)
    cli.add_argument("--folder", type=Path, default=Path("results/decision"))
    args = cli.parse_args()
    torch.set_num_threads(1)
    cv(**vars(args))
