"""How late can an oracle still repair a failed development run?

For each missing trial, keep a prefix of the issued commands and search
for a better continuation. Initial states, exact simulation and outcomes
are visible here. Each recovery is certified by independently executing
the original prefix and proposed suffix, including the full hold. Failure
to find such a suffix says nothing conclusive about reachability.
"""

from __future__ import annotations

import argparse
import json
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
from .witness import FOLDER as PROOF

ROOT = Path("results/tempo-suffix")
BASE = "aimed-via-branch-side-flow-value-boost-early-strong-school-lots-through"
PREFIXES = [15, 14, 12, 10, 8, 6, 4, 0]
N = 1024
K = 16
SOURCES = json.loads(Path(__file__).with_name("portfolio.json").read_text())


def catalog(group):
    actions, grades = [], []
    for tag in [BASE, *SOURCES]:
        with np.load(record(tag, group), allow_pickle=False) as f:
            actions.append(f["actions"])
            grades.append(f["hold"])
    n = len(actions[0])
    actions, grades = np.stack(actions, 1), np.stack(grades, 1)
    with np.load(PROOF / f"trial{group:02d}.npz", allow_pickle=False) as f:
        w = actions[:, 0].copy()
        won = grades[:, 0].copy()
        w[f["ids"]] = f["actions"]
        won[f["ids"]] = f["hold"]
    file = Path("results/tempo-oracle") / f"{DRAW}_{BASE}_s0" / f"trial{group:02d}.npz"
    with np.load(file, allow_pickle=False) as f:
        actions = np.concatenate([actions, w[:, None], f["actions"][:, None]], 1)
        grades = np.column_stack([grades, won, f["hold"]])
    require(actions.shape[:2] == grades.shape and len(grades) == n, "Portfolio")
    return actions, grades > 0


def candidates(best, turn, basis):
    b, k, h, _ = best.shape
    length = N // k
    ticks = torch.arange(h, device=best.device)[None, None, :, None]

    def random():
        return torch.rand(b, N, 1, 1, device=best.device)

    r = random()
    mask = (r < 0.51) | (ticks >= torch.floor(random() * h))
    mask = torch.where(r > 0.85, ~mask, mask)
    smooth = basis @ torch.randn(b, N, len(basis.T), 2, device=best.device)
    normal = torch.randn(b, N, h, 2, device=best.device)
    delta = torch.where(random() < 0.49, smooth, normal)
    size = (0.005 + 0.62 * random() ** 2) * (1.0 - 0.83 * ((turn % 16) / 16))
    item = best.repeat(1, length, 1, 1)
    raw = item * (1.0 + torch.where(random() < 0.27, 0.71 * random(), 0.0)) + size * delta
    varied = torch.where(mask, raw.clamp(-1, 1), item)
    return torch.cat((best, varied[:, k:]), 1)


def search(sim, table, all_u, prefix):
    n = len(table)
    state = sim.scene(table[:, 0])
    for u in all_u[:, 0, :prefix].unbind(1):
        state = sim.step(*state, u)
    target = torch.as_tensor(table[:, 1, 2:], device="cuda")
    h = DEADLINE - prefix
    prior = all_u[:, :, prefix:DEADLINE]
    if h == 1:
        # Enumerate the entire 65-by-65 grid of final commands for every miss.
        axis = torch.linspace(-1.0, 1.0, 65, device="cuda")
        grid = torch.cartesian_prod(axis, axis)
        prior = torch.cat((prior, grid[None, :, None, :].expand(n, -1, -1, -1)), 1)
    rounds = 1 if h == 1 else 32 if prefix > 0 else 96
    basis = (dct(h, min(h, 6)).T * 1.7).to("cuda")
    current = prior
    initial = all_u[:, 0, :prefix]
    output = all_u[:, 0].clone()
    tick = np.zeros(n, dtype=np.int32)
    best_cost = np.full(n, np.inf)
    for it in range(rounds):
        _, _, pose = sim.rollout(*state, current.flatten(0, 1).contiguous(), final=True)
        err = sim.center_pose(pose).view(n, -1, 3) - target[:, None]
        dist = err[..., :2].norm(dim=-1) / POSITION
        yaw = torch.atan2(err[..., 2].sin(), err[..., 2].cos()).abs() / ANGLE
        cost = torch.maximum(dist, yaw) + 0.06 * (dist + yaw)
        order = cost.topk(K, dim=1, largest=False)
        idx = order.indices
        if it > 0 and it % 16 < 6:
            # Maintain a number of lineages, each with its own best solution.
            routes = cost.view(n, -1, K)
            route_min, route_idx = routes.min(1)
            select = route_min.topk(K // 2, 1, largest=False).indices
            by_route = route_idx.gather(1, select) * K + select
            idx = torch.cat((idx[:, : K // 2], by_route), 1)
        elite = current.gather(1, idx[..., None, None].expand(-1, -1, h, 2))
        if it == 0 or (it + 1) % 8 == 0:
            cost_cpu = order.values[:, 0].cpu().numpy()
            proposal = rest(torch.cat([initial, elite[:, 0]], 1))
            _, hold, _ = evaluate(sim, table, proposal)
            improved = (tick == 0) & ((cost_cpu < best_cost) | (hold > 0))
            keep = torch.as_tensor(improved, device="cuda")
            output = torch.where(keep[:, None, None], proposal, output)
            best_cost[improved] = cost_cpu[improved]
            tick[improved & (hold > 0)] = it + 1
            if np.all(tick > 0):
                break
        if it + 1 < rounds:
            current = candidates(elite, it, basis)
    return output, tick, best_cost


def audit(sim, table, fields, original):
    u = fields["actions"]
    require(np.isfinite(u).all() and np.abs(u).max() <= 1, "Illegal")
    require(np.array_equal(fields["prefix"], PREFIXES), "Schedule")
    for j, p in enumerate(PREFIXES):
        require(np.array_equal(original[:, :p], u[:, j, :p]), "Prefix changed")
        first, hold, pose = evaluate(sim, table, torch.as_tensor(u[:, j].copy(), device="cuda"))
        require(np.array_equal(first, fields["first"][:, j]), "First arrival")
        require(np.array_equal(hold, fields["hold"][:, j]), "Hold")
        require(np.array_equal(hold > 0, fields["round"][:, j] != 0), "Recovered")
        require(np.array_equal(pose, fields["pose"][:, j]), "Pose replay")


@torch.no_grad()
def run(limit):
    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True, parents=True)
    settings, tables = generate(DRAW, dict(DEV)[DRAW])
    tic = time.monotonic()
    totals = np.zeros(3 + len(PREFIXES), int)
    for group, (s, table) in enumerate(zip(settings, tables, strict=True)):
        if limit is not None and group >= limit:
            break
        path = ROOT / f"trial{group:02d}.npz"
        actions, grades = catalog(group)
        ids = np.flatnonzero(~grades[:, 0])
        if not len(ids):
            continue
        sim = Simulator(Body(**s["body"]), len(ids), "cuda")
        cases = table[ids]
        portfolio = grades[ids].any(1)
        if not path.exists():
            data = []
            u = torch.as_tensor(actions[ids], device="cuda")
            for i, p in enumerate(PREFIXES):
                torch.manual_seed(87249410 + 100 * group + p)
                candidate, tick, cost = search(sim, cases, u, p)
                if p == 0:
                    candidate[portfolio] = u[np.arange(len(ids)), grades[ids].argmax(1)][portfolio]
                    tick[portfolio] = -1
                first, hold, pose = evaluate(sim, cases, candidate)
                data.append(
                    dict(
                        actions=candidate.cpu().numpy(),
                        first=first,
                        hold=hold,
                        pose=pose,
                        round=tick,
                        objective=cost,
                    )
                )
                # Additional choices for an earlier intervention may include
                # a later repair, since it has retained the required prefix.
                u = torch.cat((u, candidate[:, None]), 1)
            fields = {k: np.stack([x[k] for x in data], 1) for k in data[0]}
            fields.update(
                prefix=PREFIXES,
                ids=ids,
                portfolio=portfolio,
                any_rgb=grades[ids, : 1 + len(SOURCES)].any(1),
            )
            audit(sim, cases, fields, actions[ids, 0])
            with path.open("xb") as f:
                np.savez_compressed(f, **fields)
        with np.load(path, allow_pickle=False) as f:
            require(np.array_equal(f["ids"], ids), "Changed misses")
            require(np.array_equal(f["portfolio"], portfolio), "Different portfolio")
            audit(sim, cases, f, actions[ids, 0])
            step = np.maximum.accumulate(f["hold"] > 0, axis=1)
            totals += np.r_[len(ids), f["any_rgb"].sum(), portfolio.sum(), step.sum(0)]
            print(group, totals.tolist(), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int)
    run(**vars(p.parse_args()))
