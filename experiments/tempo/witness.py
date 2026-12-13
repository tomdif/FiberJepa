"""Retrospective search for valid command sequences on hard development cases.

This is an oracle diagnostic. The simulator and its hidden state can be used
freely here. Only full exact replays with bounded commands count as witnesses.
The candidate policies, training and confirmation runs never load this output.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from experiments.contour.design import DEV
from experiments.replication.design import Body, generate
from experiments.transfer.design import ANGLE, POSITION
from experiments.transfer.records import require
from experiments.transfer.scene import Simulator
from fiber.anchor import dct

from .feasibility import DEADLINE, DRAW, evaluate, record, rest

FOLDER = Path("results/tempo-witness")
PREFIX = "saturated-via-branch-side-"
BASE = PREFIX + "flow-value-boost-early-strong"
# Deliberately chosen for complementary development outcomes. This makes
# the pool an upper envelope of these particular controllers, not a policy.
SOURCES = (
    BASE,
    BASE + "-pupil",
    PREFIX + "flow-value-heavy",
    BASE + "-compress-whole",
    "saturated-via-branch-project",
    BASE + "-slope",
    BASE + "-punch",
    PREFIX + "flow-value-strong",
    PREFIX + "value-short",
    PREFIX + "value-early",
    "contour-via-branch",
    BASE + "-slope-broad-coast",
    BASE + "-compress",
    BASE + "-redraw",
    BASE + "-burst",
    "contour",
)
K = len(SOURCES)
WIDTH = 64
ROUNDS = 80


def children(a, tick, basis):
    b, k, h, _ = a.shape
    shape = (b, k, WIDTH - 1)

    def unit():
        return torch.rand((*shape, 1, 1), device=a.device)

    t = torch.arange(h, device=a.device)[:, None]
    i = unit()
    # A local perturbation can preserve a difficult approach, or an early
    # correction can recover extra travel by saturating several commands.
    j = torch.floor(unit() * h)
    mask = torch.where(i < 0.23, t < j, (t >= j) | (i > 0.58))
    white = torch.randn((*shape, h, 2), device=a.device)
    smooth = basis @ torch.randn((*shape, basis.shape[1], 2), device=a.device)
    noise = torch.where(unit() < 0.45, white, smooth)
    scale = 0.008 + (0.38 + 0.25 * unit()) * unit().square() * (1.0 - (tick % 20) / 21)
    stretch = torch.where(unit() < 0.24, unit() * 0.59, 0.0)
    parent = a[:, :, None]
    value = torch.where(mask, parent * (1.0 + stretch) + scale * noise, parent)
    return torch.cat((parent, value.clamp(-1.0, 1.0)), 2).flatten(1, 2)


def optimize(sim, cases, parents):
    b = len(cases)
    state = sim.scene(cases[:, 0])
    goal = torch.as_tensor(cases[:, 1, 2:], device="cuda")
    basis = (dct(DEADLINE, 6).T * torch.tensor([2.0, 1.7, 1.3, 1.0, 0.75, 0.50])).to("cuda")
    ticks = np.zeros(b, dtype=np.int32)
    output = rest(parents[:, 0])
    for i in range(ROUNDS):
        trial = children(parents, i, basis)
        _, _, q = sim.rollout(*state, trial.flatten(0, 1), final=True)
        diff = sim.center_pose(q).reshape(b, K * WIDTH, 3) - goal[:, None]
        d = diff[..., :2].norm(dim=-1) / POSITION
        a = torch.atan2(diff[..., 2].sin(), diff[..., 2].cos()).abs() / ANGLE
        loss = torch.maximum(d, a) + 0.075 * (d + a)
        # Maintain multiple routes even after the best path has stabilized.
        top = loss.topk(8, dim=1, largest=False).indices
        by_route = loss.view(b, K, WIDTH).amin(dim=2)
        head = by_route.topk(8, dim=1, largest=False).indices
        best = loss.view(b, K, WIDTH).argmin(dim=2)
        best = best + WIDTH * torch.arange(K, device="cuda")
        ids = torch.cat((top, best.gather(1, head)), 1)
        if i < 10:
            ids = best.gather(1, by_route.argsort(1))
        parents = trial.gather(1, ids[..., None, None].expand(-1, -1, DEADLINE, 2))
        if i in (0, 3, 9, 19, 39, 59, 79):
            candidate = rest(parents[:, 0])
            _, hold, _ = evaluate(sim, cases, candidate)
            update = torch.as_tensor(ticks == 0, device="cuda")
            output = torch.where(update[:, None, None], candidate, output)
            ticks[(ticks == 0) & (hold > 0)] = i + 1
            if (ticks > 0).all():
                break
    return output, ticks


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    settings, tables = generate(DRAW, dict(DEV)[DRAW])
    FOLDER.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    totals = np.zeros(3, dtype=int)
    for j, (s, table) in enumerate(zip(settings, tables, strict=True)):
        path = FOLDER / f"trial{j:02d}.npz"
        data = []
        for name in SOURCES:
            with np.load(record(name, j), allow_pickle=False) as f:
                data.append((f["actions"], f["hold"]))
        actions = np.stack([r[0] for r in data], 1)
        valid = np.stack([r[1] for r in data], 1) > 0
        ids = np.flatnonzero(~valid[:, 0])
        if not len(ids):
            continue
        cases = table[ids]
        body = Body(**s["body"])
        sim = Simulator(body, len(ids), "cuda")
        known = valid[ids].any(1)
        if not path.exists():
            candidate = actions[ids, valid[ids].argmax(1)].copy()
            times = np.where(known, -1, 0)
            if not known.all():
                seed = torch.as_tensor(actions[ids[~known], :, :DEADLINE], device="cuda")
                torch.manual_seed(793834 + j)
                cmd, it = optimize(Simulator(body, len(seed), "cuda"), cases[~known], seed)
                candidate[~known] = cmd.cpu().numpy()
                times[~known] = it
            first, hold, pose = evaluate(sim, cases, torch.as_tensor(candidate, device="cuda"))
            require(np.array_equal(hold > 0, times != 0), "Replay changed")
            with path.open("xb") as f:
                np.savez_compressed(
                    f, ids=ids, actions=candidate, pose=pose, first=first, hold=hold, search=times
                )
        with np.load(path, allow_pickle=False) as f:
            require(np.array_equal(ids, f["ids"]), "Different misses")
            u = f["actions"]
            require(np.isfinite(u).all() and np.abs(u).max() <= 1.0, "Commands")
            first, hold, pose = evaluate(sim, cases, torch.as_tensor(u, device="cuda"))
            require(np.array_equal(f["pose"], pose) and np.array_equal(hold, f["hold"]), "Physics")
            require(np.array_equal(f["first"], first), "Entry")
            require(np.array_equal(f["search"] == -1, known), "Portfolio")
            require(np.array_equal(f["search"] != 0, hold > 0), "Witness")
        totals += (len(ids), known.sum(), (hold > 0).sum())
        print(j, totals.tolist(), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
