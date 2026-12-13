"""Privileged offline search for feasible trajectories on development starts.

The solver below sees exact states, explores alternative futures in the
evaluator and keeps solutions after replay. It is strictly a reachability
diagnostic. No command, state or grade here is available for fitting or at
test time. A failed search is not evidence of impossibility.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.contour.design import DEV
from experiments.replication.design import Body, errors, generate
from experiments.transfer.design import ANGLE, POSITION, STEPS, attainment
from experiments.transfer.records import require
from fiber.anchor import dct

from .pilots import ROOT

DRAW = 572923
ARMS = (
    "saturated-via-branch-side",
    "saturated-via-branch-debt",
    "contour-via-branch",
    "saturated-via-branch",
    "contour",
    "contour-via",
    "saturated",
    "contour-branch",
)
OUT = Path("results/tempo-feasible")
DEADLINE = 16
WIDTH = 512
ELITE = 16
ITERS = 48


def record(arm, j):
    return ROOT / f"{DRAW}_{arm}_s0" / f"trial{j:02d}.npz"


def evaluate(sim, cases, u):
    p, v, q = sim.scene(cases[:, 0])
    frames = []
    for a in u.unbind(1):
        p, v, q = sim.step(p, v, q, a)
        frames.append(q)
    xyz = torch.stack(frames, 1).cpu().numpy()
    first, end = attainment(*errors(cases, sim.body, xyz))
    return first, end, xyz


def rest(controls):
    """Continue with a legal passive stop. The grader checks every step."""
    out = [controls]
    past = controls[..., -2, :]
    prev = controls[..., -1, :]
    for _ in range(STEPS - DEADLINE):
        u = (-0.379 * prev + 0.0026 * past).clamp(-1.0, 1.0)
        out.append(u[..., None, :])
        past, prev = prev, u
    return torch.cat(out, -2)


def candidates(best, basis, k):
    batch = len(best)
    size = WIDTH - ELITE
    v = best.repeat(1, size // ELITE, 1, 1)

    def uniform():
        return torch.rand((batch, size, 1, 1), device=v.device)

    def noise(n):
        return torch.randn((batch, size, 2, n), device=v.device)

    shape = (noise(6) @ basis).transpose(-1, -2)
    white = noise(DEADLINE).transpose(-1, -2)
    shape = torch.where(uniform() < 0.16, white, shape)
    # Alternate a prefix, a suffix and a whole-plan perturbation.
    ticks = torch.arange(DEADLINE, device=v.device)[:, None]
    mask = ticks >= torch.floor(uniform() * DEADLINE)
    side = uniform()
    active = torch.where(side < 0.18, ~mask, mask) | (side > 0.44)
    scale = (0.014 + 0.76 * uniform() ** 2) * (0.09 + 0.91 * (1.0 - (k % 16) / 16))
    child = (v + shape * scale * active).clamp(-1.0, 1.0)
    return torch.cat((best, child), 1)


def find(sim, cases, parents):
    state = sim.scene(cases[:, 0])
    target = torch.as_tensor(cases[:, 1, 2:], device="cuda")
    best = parents.repeat(1, ELITE // len(ARMS), 1, 1)
    basis = (dct(DEADLINE, 6) * torch.tensor([1.9, 1.7, 1.4, 1.0, 0.8, 0.65])[:, None]).to("cuda")
    selected = rest(best[:, 0])
    chosen = torch.zeros(len(cases), dtype=torch.long, device="cuda")
    quality = torch.full((len(cases),), torch.inf, device="cuda")
    for i in range(ITERS):
        a = candidates(best, basis, i)
        # This is an evaluator-only query against real simulation dynamics.
        pos, vel, q = sim.rollout(*state, a.flatten(0, 1), final=True)
        y = sim.center_pose(q).reshape(len(cases), WIDTH, 3)
        d = y - target[:, None]
        gap = d[..., :2].norm(dim=-1) / POSITION
        yaw = torch.atan2(d[..., 2].sin(), d[..., 2].cos()).abs() / ANGLE
        score = torch.maximum(gap, yaw) + 0.12 * (gap + yaw)
        top = score.topk(ELITE, 1, largest=False)
        best = a.gather(1, top.indices[..., None, None].expand(-1, -1, DEADLINE, 2))
        # Keep the first feasible certificate permanently, or the closest
        # observed approach if none was found. Regrade without approximation.
        if i in (0, 1, 3, 7, 11, 15, 23, 31, 39, 47):
            cand = rest(best[:, 0])
            _, end, _ = evaluate(sim, cases, cand)
            valid = torch.as_tensor(end > 0, device="cuda")
            better = (chosen == 0) & (valid | (top.values[:, 0] < quality))
            selected = torch.where(better[:, None, None], cand, selected)
            quality = torch.where(better, top.values[:, 0], quality)
            chosen = torch.where(valid & (chosen == 0), i + 1, chosen)
            if bool(torch.all(chosen > 0)):
                break
    return selected, chosen.cpu().numpy()


@torch.no_grad()
def run(folder=OUT):
    from experiments.transfer.scene import Simulator

    torch.set_num_threads(2)
    folder.mkdir(exist_ok=True, parents=True)
    settings, tasks = generate(DRAW, dict(DEV)[DRAW])
    tic = time.monotonic()
    missed = recovered = 0
    for j, (s, rows) in enumerate(zip(settings, tasks, strict=True)):
        file = folder / f"trial{j:02d}.npz"
        with np.load(record(ARMS[0], j), allow_pickle=False) as f:
            ids = np.flatnonzero(f["hold"] < 0)
        if not len(ids):
            continue
        cases = rows[ids]
        body = Body(**s["body"])
        sim = Simulator(body, len(cases), "cuda")
        missed += len(cases)
        if file.exists():
            with np.load(file, allow_pickle=False) as f:
                x = dict(f)
            require(np.array_equal(x["ids"], ids), "Reset")
            actions = torch.as_tensor(x["actions"], device="cuda")
            first, end, pose = evaluate(sim, cases, actions)
            require(np.array_equal(x["pose"], pose) and np.array_equal(end, x["hold"]), "Replay")
        else:
            parents = []
            for arm in ARMS:
                with np.load(record(arm, j), allow_pickle=False) as f:
                    parents.append(f["actions"][ids, :DEADLINE])
            torch.manual_seed(981339 + j)
            init = torch.as_tensor(np.stack(parents, axis=1), device="cuda")
            actions, step = find(sim, cases, init)
            first, end, pose = evaluate(sim, cases, actions)
            require(np.array_equal(step > 0, end > 0), "Unstable witness")
            require(torch.isfinite(actions).all() and actions.abs().max() <= 1.0, "Bounds")
            with file.open("xb") as f:
                np.savez_compressed(
                    f,
                    ids=ids,
                    actions=actions.cpu().numpy(),
                    first=first,
                    hold=end,
                    pose=pose,
                    iteration=step,
                )
        recovered += int((end > 0).sum())
        print(
            j,
            "development misses with a certificate",
            recovered,
            "of",
            missed,
            round(time.monotonic() - tic, 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=OUT)
    run(**vars(p.parse_args()))
