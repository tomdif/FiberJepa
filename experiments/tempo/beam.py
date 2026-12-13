"""Search development failures forward from reset with a simulator in the loop.

Each branch is a legal control. The search reads hidden state and tries
many continuations. Only the final replay can certify a path. This is an
exploratory diagnostic and never a deployable policy or training set.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.transfer.design import ANGLE, HOLD, POSITION
from experiments.transfer.records import require

from .boundary import shoot, stop
from .development import DRAW, inputs

ROOT = Path("results/tempo-beam")
REPEAT = 24


def distinct_costs(points, cost, count, buckets):
    """Prefer different contact states, keeping the best score in each hash bucket."""
    # Quantize for diversity only. The solver always sees the original state.
    code = points.to(torch.int64)
    ix = (
        (
            code
            * code.new_tensor(
                [73856093, 19349663, 83492791, 14919239, 26654351, 2246822519, 319301]
            )
        ).sum(1)
    ) % buckets
    low = torch.full((buckets,), math.inf, dtype=cost.dtype, device=cost.device)
    low.scatter_reduce_(0, ix, cost, reduce="amin", include_self=True)
    diverse = cost + 1.0e4 * (cost > low[ix])
    return diverse.topk(count, largest=False).indices


def generate(p, v, z, last, r):
    # Uniform headings, maximum commands, moves approximately through a
    # contact point, and a few very slow strokes along an interior edge.
    n = len(p)
    d = r[:, :, :2] * 2.0 - 1.0
    impulse = F.normalize(d, p=math.inf, dim=-1)
    xy = z[:, :2] - p
    aim = xy[:, None] + d * 94.0 - v[:, None] * 0.032
    direct = (aim / 28.0).clamp(-1, 1)
    coast = ((xy[:, None] - v[:, None] * 0.033) / 42.0).clamp(-1.0, 1.0)
    following = (last[:, None] + 0.27 * d).clamp(-1.0, 1.0)
    micro = impulse * torch.where(impulse.abs() >= 0.999, 1.0, torch.exp(-5.0 * r[:, :, 2:]))
    sample = torch.cat(
        (
            d[:, :5],
            impulse[:, 5:12],
            direct[:, 12:15],
            following[:, 15:18],
            micro[:, 18:23],
            coast.expand(n, 1, 2),
        ),
        1,
    )
    return sample.contiguous()


def choose(p, v, z, goal, start, t, stop_at, width):
    n = len(p)
    delta = goal[:2] - z[:, :2]
    phi = z[:, 2] - goal[2]
    angle = torch.atan2(phi.sin(), phi.cos()).abs()
    dist = delta.norm(dim=1)
    norm = delta.abs().amax(1)
    direction = F.normalize(delta, dim=1)
    arm = p + v * 0.030 - z[:, :2]
    stand = (arm + direction * 51.0).abs().amax(1)
    distance = arm.norm(dim=1)
    yaw = z[:, 2] - start[4]
    turning = torch.atan2(yaw.sin(), yaw.cos()).abs()
    shift = (z[:, :2] - start[2:4]).norm(dim=1)
    # Allocate separate quotas to progress, the approach and initial escape.
    # These approximate priorities are never checked as a success condition.
    work = 0.59 * dist + 0.41 * norm
    close = (dist / 40).clamp(max=1.0)
    effort = work + close * (stand - 24).clamp_min(0) * 0.64 + angle * 20
    terminal = torch.maximum(dist / POSITION, angle / ANGLE)
    flee = work - 0.6 * shift - 35 * turning + 0.58 * (distance - 62).clamp_min(0)
    leap = work + 0.35 * (distance - 58.0).clamp_min(0) - turning * 12.0
    coords = torch.cat([p / 7, z[:, :2] / 5, z[:, 2:3] / 0.079, v / 360], 1)
    n0 = width // 4
    expo = max(0.0, 1.0 - (stop_at - t) / 6)
    rank = terminal * 21
    mix = expo * rank + (1 - expo) * effort
    scores = (mix, leap, flee if t < stop_at - 2 else rank, work + 0.36 * stand * close + angle * 7)
    salt = torch.rand((4, n), device=p.device)
    cells = []
    for i, score in enumerate(scores):
        cell_size = (0.59, 1.0, 1.9, 3.0)[i]
        varied = torch.floor(coords / cell_size + 0.17 * i)
        ids = distinct_costs(varied, score + (1.5 if i < 2 else 3.0) * salt[i], n0, width * 32)
        cells.append(ids)
    return torch.cat(cells), terminal


def check_paths(sim, rows, cmd):
    # Execute an ordinary passive stop for every near-goal command prefix.
    full = stop(cmd)
    y, first, last = shoot(sim, np.repeat(rows, len(full), axis=0), full)
    return full, first, last, y


@torch.no_grad()
def search(sim, rows, seed, width, max_entry, verbose=False, probe=False):
    torch.manual_seed(seed)
    goal = torch.as_tensor(rows[0, 1, 2:].copy(), device="cuda")
    initial = torch.as_tensor(rows[0, 0].copy(), device="cuda")
    p, v, q = [x.repeat(width, 1) for x in sim.scene(rows[:, 0])]
    history = torch.zeros((width, 0, 2), device=p.device)
    previous = F.normalize((initial[2:4] - p), p=math.inf, dim=1)
    curve = []
    for t in range(1, max_entry + 1):
        z = sim.center_pose(q)
        r = torch.rand((width, REPEAT, 4), device=p.device)
        actions = generate(p, v, z, previous, r)
        branches = actions.reshape(-1, 2)
        step = sim.rollout(p, v, q, branches[:, None], final=True)
        center = sim.center_pose(step[2])
        keep, gap = choose(*step[:2], center, goal, initial, t, max_entry, width)
        top = gap.topk(24, largest=False)
        best = top.indices
        curve.append(float(top.values[0]))
        if verbose:
            a = int(best[0])
            print(
                t,
                round(curve[-1], 3),
                step[0][a].cpu().numpy().round(2),
                center[a].cpu().numpy().round(2),
                flush=True,
            )
        if t >= 2 and (curve[-1] <= 1.001 or t == max_entry):
            u = torch.cat([history[best // REPEAT], branches[best, None]], 1)
            full, first, end, pose = check_paths(sim, rows, u)
            if (end > 0).any() or t == max_entry:
                j = int((end > 0).argmax())
                record = dict(
                    actions=full[j].cpu().numpy(),
                    pose=pose[j],
                    first=first[j],
                    hold=end[j],
                    best=np.array(curve),
                    seed=seed,
                    width=width,
                )
                if probe:
                    # Keep the best paths from the final step and separate
                    # paths of the diverse set for local refinement.
                    ids = torch.cat([best, keep[:48]])
                    prefix = torch.cat([history[ids // REPEAT], branches[ids, None]], 1)
                    if t < max_entry:
                        prefix = torch.nn.functional.pad(
                            stop(prefix), (0, 0, 0, max(0, max_entry - t - HOLD + 1))
                        )[:, :max_entry]
                    return record, prefix
                return record
        previous = branches[keep]
        history = torch.cat((history[keep // REPEAT], previous[:, None]), 1)
        p, v, q = [x[keep] for x in step]
    raise ValueError("No result")


def verify(sim, rows, data):
    cmd = data["actions"]
    require(np.isfinite(cmd).all() and np.abs(cmd).max() <= 1, "Bounds")
    pose, first, last = shoot(sim, rows, torch.as_tensor(cmd[None].copy(), device="cuda"))
    require(np.array_equal(pose[0], data["pose"]), "State mismatch")
    require(int(first[0]) == int(data["first"]) and int(last[0]) == int(data["hold"]), "Grade")


def run(pair, case, seed, width, max_entry, verbose, directory):
    from experiments.transfer.scene import Simulator

    torch.set_num_threads(2)
    tic = time.monotonic()
    require(width >= 16 and width % 4 == 0 and 2 <= max_entry <= 100, "Dimensions")
    body, tasks = inputs(DRAW)[pair]
    sim = Simulator(body, 1, "cuda")
    rows = tasks[case : case + 1]
    controls = search(sim, rows, seed, width, max_entry, verbose)
    verify(sim, rows, controls)
    print(
        "beam",
        pair,
        case,
        seed,
        width,
        int(controls["hold"]),
        round(time.monotonic() - tic, 2),
        flush=True,
    )
    if directory:
        directory.mkdir(exist_ok=True, parents=True)
        path = directory / f"{pair}_{case}_{seed}_{width}_{max_entry}.npz"
        with path.open("xb") as out:
            np.savez_compressed(out, **controls)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pair", type=int, default=17)
    cli.add_argument("--case", type=int, default=24)
    cli.add_argument("--seed", type=int, default=44261)
    cli.add_argument("--width", type=int, default=4096)
    cli.add_argument("--max-entry", type=int, default=60)
    cli.add_argument("--verbose", action="store_true")
    cli.add_argument("--directory", type=Path)
    run(**vars(cli.parse_args()))
