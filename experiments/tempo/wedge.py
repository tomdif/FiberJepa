"""Compress known corner solutions and check their sensitivity to command noise.

This experiment is privileged, exploratory and specific to a known development
jam. It deliberately selects candidates from earlier successful replays.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.transfer.design import HOLD
from experiments.transfer.records import require

from .beam import ROOT, verify
from .boundary import improve, shoot
from .development import DRAW, inputs, load

JAM = (17, 24)
SEEDS = (1, 2, 3, 4, 44261)
BASE = tuple(f"17_24_{s}_12288_32.npz" for s in SEEDS[:-1]) + ("17_24_44261_4096_60.npz",)
STDS = (0.0001, 0.001, 0.005, 0.01)
N = 512


def omit(u, h):
    """Remove one command at every possible point and try redistributing the impulse."""
    n = len(u)
    t = torch.arange(h + 1, device=u.device)
    ids = t[None, :h] + (t[None, :h] >= t[:, None]).long()
    shorter = u[:, ids]
    loss = u[:, : h + 1].sum(1)[:, None] - shorter.sum(2)
    d = loss[:, :, None, :]
    free = 1 - torch.sign(d) * shorter
    spread = shorter + d * free / free.sum(2, keepdim=True).clamp_min(1.0e-6)
    return torch.cat([shorter, spread.clamp(-1.0, 1.0)], 1).reshape(n, -1, h, 2)


def jitter(sim, case, cmd, seed):
    """For an open-loop sequence, perturb each issued command independently."""
    torch.manual_seed(seed)
    noise = torch.randn(N, *cmd.shape, device=cmd.device)
    counts = []
    for s in STDS:
        u = (cmd[None] + s * noise).clamp(-1.0, 1.0)
        _, _, end = shoot(sim, np.repeat(case, N, axis=0), u)
        counts.append(int((end > 0).sum()))
    return counts


@torch.no_grad()
def run(folder, verify_only):
    from experiments.transfer.scene import Simulator

    torch.set_num_threads(2)
    tic = time.monotonic()
    j, k = JAM
    body, cases = inputs(DRAW)[j]
    rows = cases[k : k + 1]
    one = Simulator(body, 1, "cuda")
    sim = Simulator(body, len(SEEDS), "cuda")
    prior = [load(folder / f) for f in BASE]
    for item in prior:
        verify(one, rows, item)
    # Keep all five lineages. The first horizon is 31, or 40 commands with the hold.
    elite = torch.as_tensor(np.stack([r["actions"][:32] for r in prior]), device="cuda")
    repeated = np.repeat(rows, len(prior), axis=0)
    for h in range(31, 20, -1):
        path = folder / f"shorten{h:02d}.npz"
        if not path.exists():
            require(not verify_only, "Missing record")
            torch.manual_seed(81930 + h)
            parents = omit(elite, h)
            varied, _ = improve(sim, repeated, parents, 192)
            pose, first, last = shoot(sim, repeated, varied)
            record = dict(actions=varied.cpu().numpy(), pose=pose, first=first, hold=last)
            with path.open("xb") as f:
                np.savez_compressed(f, **record)
        data = load(path)
        u = torch.as_tensor(data["actions"].copy(), device="cuda")
        require(
            u.shape == (len(prior), h + HOLD - 1, 2) and u.isfinite().all() and u.abs().max() <= 1,
            "Controls",
        )
        for a, key in zip(shoot(sim, repeated, u), ("pose", "first", "hold"), strict=True):
            require(np.array_equal(a, data[key]), key)
        print(h, data["hold"].tolist(), round(time.monotonic() - tic, 1), flush=True)
        elite = u[:, :h]
    # Noise is evaluated after the clean search. It never influences which path to keep.
    rows_out = []
    for i, item in enumerate(prior):
        cmd = torch.as_tensor(item["actions"], device="cuda")
        rows_out.append([0, i, int(item["hold"]), *jitter(one, rows, cmd, 60120)])
    for h in range(31, 20, -1):
        item = load(folder / f"shorten{h:02d}.npz")
        for i in np.flatnonzero(item["hold"] > 0):
            cmd = torch.as_tensor(item["actions"][i], device="cuda")
            rows_out.append([h, int(i), int(item["hold"][i]), *jitter(one, rows, cmd, 60120 + h)])
    results = np.array(rows_out, dtype=int)
    print("Noise", results.tolist(), flush=True)
    path = folder / "noise.npz"
    if not path.exists() and not verify_only:
        with path.open("xb") as f:
            np.savez_compressed(f, records=results, std=np.array(STDS), n=N)
    require(np.array_equal(load(path)["records"], results), "Changed noise test")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--verify-only", action="store_true")
    run(**vars(p.parse_args()))
