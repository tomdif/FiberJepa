"""Post-registration ideas. This module can only select unblinded development draws."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.contour.design import DEV
from experiments.contour.run import episode
from experiments.replication.design import COUNT, Body, Camera, generate
from experiments.replication.run import score
from experiments.transfer.design import SEEDS
from experiments.transfer.records import require
from experiments.transfer.scene import Renderer, Simulator
from fiber.pro.policy import Packed
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.model import load

DEST = Path("results/tempo-next")


def fit(kind, seed, device):
    return load(f"models/relay/tempo_{kind}_{seed}.pt", device)


class Blend:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def __call__(self, z):
        return (self.a(z) + self.b(z)) * 0.5


class Mixture:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def sample(self, x, g, box, noise, n):
        if noise.shape[1] == 1:
            k = len(noise) // 2
            return torch.cat(
                [
                    self.a.sample(x[:k], g[:k], box[:k], noise[:k], n),
                    self.b.sample(x[k:], g[k:], box[k:], noise[k:], n),
                ],
                0,
            )
        k = noise.shape[1] // 2
        return torch.cat(
            [self.a.sample(x, g, box, noise[:, :k], n), self.b.sample(x, g, box, noise[:, k:], n)],
            1,
        )


@torch.no_grad()
def make(name, seed, device="cuda", batch=COUNT, graph=True, rectify=False):
    if name == "tempo":
        return TempoPolicy(batch, device, seed=seed, graph=graph, rectify=rectify)
    p = TempoPolicy(batch, device, seed=seed, graph=False, rectify=rectify)
    s = p.search
    if name in ("relay", "relay_time", "relay_actions", "mixed", "mixed_actions", "mixed_time"):
        if name in ("relay", "relay_time"):
            s.critic = fit("time", seed, device)
        if name in ("relay", "relay_actions"):
            s.flow = fit("inverse", seed, device)
        if name in ("mixed", "mixed_time"):
            s.critic = Blend(s.critic, fit("time", seed, device))
        if name in ("mixed", "mixed_actions"):
            s.flow = Mixture(s.flow, fit("inverse", seed, device))
    elif name in (
        "margin",
        "boost_margin",
        "quick_margin",
        "open_margin",
        "late_margin",
        "mix_margin",
    ):
        from .margins import Request

        s.flow = Request(s, seed, name)
    elif name in ("arrival", "priority", "dual_read", "early_read", "risk_read"):
        from .arrival import Arrivals

        p.search = Arrivals(s, seed, name)
    elif name in ("frontier", "slope_raw", "slope_smooth", "deep", "repeat", "wide", "hybrid"):
        from .refine import Refine

        p.search = Refine(s, name)
    elif name in ("near", "strike", "glance", "together"):
        from .intercept import Intercept

        p.search = Intercept(s, name)
    else:
        raise ValueError(name)
    p.solver = Packed(p.search, batch, graph)
    return p


@torch.no_grad()
def evaluate(arms, draw, seed, n, save):
    limit = dict(DEV)[draw]
    n = n or limit
    require(0 < n <= limit, "Development only")
    settings, table = generate(draw, n)
    torch.set_num_threads(2)
    images = {}
    for tag in arms:
        start = time.monotonic()
        p = make(tag, seed)
        folder = DEST / f"{draw}_{tag}_s{seed}"
        if save:
            folder.mkdir(parents=True, exist_ok=True)
        stats = []
        for j, (s, tasks) in enumerate(zip(settings, table, strict=True)):
            body = Body(**s["body"])
            sim = Simulator(body, COUNT, "cuda")
            eye = Renderer(body, Camera(**s["camera"]), "cuda")
            initial, aligned, record = episode(p, sim, eye, tasks, s["rng"])
            # More expensive searches may use additional random draws.
            rgb = (initial["goal"], initial["start"], aligned)
            require(images.setdefault(j, rgb) == rgb, "Different RGB inputs")
            outcomes = score(tasks, body, record)
            hit = np.asarray(outcomes["hold"])
            result = record | outcomes
            file = f"trial{j:02d}.npz"
            ref = Path("results/tempo-dev") / f"{draw}_aimed-release_s{seed}" / file
            wins = losses = 0
            if ref.exists():
                with np.load(ref, allow_pickle=False) as first:
                    if tag == "tempo":
                        require(
                            np.array_equal(first["actions"], record["actions"]), "Deployment parity"
                        )
                    wins = int(((first["hold"] < 0) & (hit > 0)).sum())
                    losses = int(((first["hold"] > 0) & (hit < 0)).sum())
            stats.append([int((hit > 0).sum()), wins, losses, int(((hit > 0) & (hit < 23)).sum())])
            if save:
                path = folder / file
                if path.exists():
                    with np.load(path, allow_pickle=False) as old:
                        require(
                            all(np.array_equal(old[k], v) for k, v in result.items()),
                            "Changed pilot",
                        )
                else:
                    with path.open("xb") as f:
                        np.savez_compressed(f, **result)
        solved, won, lost, early = np.sum(stats, 0)
        print(
            tag,
            seed,
            draw,
            solved,
            "of",
            COUNT * n,
            "gains",
            won,
            "losses",
            lost,
            "by22",
            early,
            "s",
            round(time.monotonic() - start, 1),
            flush=True,
        )
        del p
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+")
    parser.add_argument("--draw", type=int, choices=dict(DEV), default=572923)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=0)
    parser.add_argument("--n", type=int)
    parser.add_argument("--save", action="store_true")
    evaluate(**vars(parser.parse_args()))
