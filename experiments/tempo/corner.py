"""Can a trapped start be released at all? A development-only oracle.

Replay bounded commands in the evaluator from a known state. Search for
motion along either board edge. This tests whether any such trajectories
exist. No solver, grade, state or action here is used to train a policy.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from experiments.contour.design import DEV
from experiments.replication.design import Body, generate
from experiments.transfer.records import require
from experiments.transfer.scene import Simulator
from fiber.anchor import dct

from .feasibility import DRAW
from .recovery import FOLDER
from .search import lift
from .witness import BASE

ROOT = Path("results/tempo-corner")
HORIZON = 24
N = 4096
TOP = 64
ROUNDS = 36


def propose(state, c):
    p, v, _ = state
    p = p + 0.036 * v
    size = (len(p), N, 2)
    origin = p[:, None, :]
    points = []
    for i in range(6):
        r = torch.rand(size, device=p.device)
        points.append((c[:, None, :2] + 220.0 * (r - 0.5)).clamp(22, 489))
    speed = torch.rand((*size[:2], 6), device=p.device) * 0.8 + 0.2
    return lift(
        origin,
        points,
        speed.split(1, -1),
        torch.arange(1, HORIZON + 1, device=p.device),
        torch.eye(2, device=p.device) / 40.68,
    )


def find(sim, state):
    p, _, pose = state
    c = sim.center_pose(pose)
    b = len(p)
    trials = propose(state, c)
    result = trials[:, 0]
    mode = torch.arange(N, device=p.device)[None, :, None, None]
    time_steps = torch.arange(HORIZON, device=p.device)[None, None, :, None]
    basis = dct(HORIZON, 8).to(p.device)
    score = torch.full((b,), -torch.inf, device=p.device)
    for i in range(ROUNDS):
        _, _, q = sim.rollout(*state, trials.flatten(0, 1), final=True)
        end = sim.center_pose(q).reshape(b, N, 3)
        diff = 255.5 - end[..., :2]
        gained = (c[:, None, :2] - 255.5).abs() - diff.abs()
        value = gained.amax(-1) + 0.35 * gained.amin(-1)
        top = value.topk(TOP, dim=1)
        selected = trials.gather(1, top.indices[..., None, None].expand(-1, -1, HORIZON, 2))
        result = torch.where((top.values[:, 0] > score)[:, None, None], selected[:, 0], result)
        score = torch.maximum(score, top.values[:, 0])
        if float(score.min()) > 130:
            break
        keep = selected.repeat(1, N // TOP, 1, 1)
        noise = (torch.randn((b, N, 2, 8), device=p.device) @ basis).transpose(-1, -2)
        scale = (0.02 + torch.rand((b, N, 1, 1), device=p.device) ** 2) * (0.96 - 0.4 * i / ROUNDS)
        suffix = torch.rand((b, N, 1, 1), device=p.device) * HORIZON
        vary = ((mode % 5) < 2) | (time_steps >= suffix)
        test = (keep + noise * scale * vary).clamp(-1.0, 1.0)
        trials = torch.where(mode < TOP, keep, test)
    return result, score


def replay(sim, state, u):
    p, v, q = state
    records = []
    for a in u.unbind(1):
        p, v, q = sim.step(p, v, q, a)
        records.append(torch.cat([p, v, q], 1))
    origin = sim.center_pose(state[2])[:, :2]
    current = sim.center_pose(q)[:, :2]
    gained = (origin - 255.5).abs() - (current - 255.5).abs()
    return torch.stack(records, 1), gained.amax(-1) + 0.35 * gained.amin(-1)


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    settings, tasks = generate(DRAW, dict(DEV)[DRAW])
    ROOT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for j, (s, table) in enumerate(zip(settings, tasks, strict=True)):
        path = FOLDER / "renew" / f"{DRAW}_{BASE}_s0" / f"trial{j:02d}.npz"
        with np.load(path, allow_pickle=False) as f:
            ids = np.flatnonzero(f["hold"] < 0)
            if not len(ids):
                continue
            held = [
                np.array(f[k][ids][:, [15, 24, 59, 99]]) for k in ("pusher", "velocity", "pose")
            ]
        sim = Simulator(Body(**s["body"]), 5 * len(ids), "cuda")
        initial = sim.scene(table[ids, 0])
        state = tuple(
            torch.cat([v[:, None], torch.as_tensor(w, device="cuda")], 1).flatten(0, 1)
            for v, w in zip(initial, held, strict=True)
        )
        out = ROOT / f"trial{j:02d}.npz"
        if not out.exists():
            torch.manual_seed(117334 + j)
            u, expected = find(sim, state)
            trace, achieved = replay(sim, state, u)
            require(torch.equal(achieved, expected), "Independent replay")
            with out.open("xb") as f:
                np.savez_compressed(
                    f,
                    ids=ids,
                    actions=u.cpu().numpy(),
                    trace=trace.cpu().numpy(),
                    gained=achieved.cpu().numpy(),
                    starts=[0, 16, 25, 60, 100],
                )
        with np.load(out, allow_pickle=False) as f:
            a = torch.as_tensor(f["actions"], device="cuda")
            require(torch.isfinite(a).all() and a.abs().max() <= 1.0, "Invalid oracle commands")
            trace, achieved = replay(sim, state, a)
            require(np.array_equal(trace.cpu().numpy(), f["trace"]), "Trace changed")
            require(np.array_equal(achieved.cpu().numpy(), f["gained"]), "Score changed")
            print(j, ids.tolist(), f["gained"].round(2), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
