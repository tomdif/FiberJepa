"""Hindsight search on fixed development misses only.

This is a privileged reachability study. It uses exact object poses, the
simulator, previously scored controls and outcomes. It supplies no labels,
observations, scores or commands to any online controller or fitting code.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.transfer.design import ANGLE, HOLD, POSITION, STEPS
from experiments.transfer.records import require

from .development import BASE, DRAW, inputs, pilot
from .statistics import grade

START = STEPS - HOLD + 1
END = 25
ROOT = Path("results/tempo-boundary")
SOURCES = {"tempo-dev": 108, "tempo-next": 28, "tempo-oracle": 1}
WIDTH = 24
TRIALS = 64


def archive(root, j):
    """Combine published controls. Missing privileged records use the failed original."""
    name = f"trial{j:02d}.npz"
    with np.load(root / "tempo-dev" / pilot(DRAW, BASE) / name, allow_pickle=False) as f:
        ids = np.flatnonzero(f["hold"] < 0)
        base = f["actions"][ids]
    seq, win = [], []
    for directory, count in SOURCES.items():
        files = sorted((root / directory).glob(f"{DRAW}_*/{name}"))
        require(len(files) == count, directory)
        for p in files:
            with np.load(p, allow_pickle=False) as f:
                seq.append(f["actions"][ids])
                win.append(f["hold"][ids] > 0)
    for directory in ("tempo-feasible", "tempo-witness", "tempo-suffix"):
        with np.load(root / directory / name, allow_pickle=False) as f:
            row = f["ids"]
            present, a, y = np.intersect1d(ids, row, return_indices=True)
            u = f["actions"][y].reshape(len(present), -1 if len(present) else 1, STEPS, 2)
            ok = f["hold"][y].reshape(len(present), u.shape[1]) > 0
            for i in range(u.shape[1]):
                cmd = base.copy()
                cmd[a] = u[:, i]
                good = np.zeros(len(ids), bool)
                good[a] = ok[:, i]
                seq.append(cmd)
                win.append(good)
    flag = np.stack(win, 1)
    all_u = np.stack(seq, 1)
    known = all_u[np.arange(len(ids)), flag.argmax(1)]
    return ids, all_u, flag[:, :136].any(1), flag.any(1), known


def stop(a):
    """Damp residual velocity. The command sequence still requires an exact replay."""
    out = [a]
    old, last = a[..., -2, :], a[..., -1, :]
    for _ in range(HOLD - 1):
        old, last = last, (0.0026 * old - 0.379 * last).clamp(-1, 1)
        out.append(last[..., None, :])
    return torch.cat(out, -2)


def shoot(sim, rows, u):
    p, v, q = sim.scene(rows[:, 0])
    poses = []
    for a in u.unbind(1):
        p, v, q = sim.step(p, v, q, a)
        poses.append(q)
    pose = torch.stack(poses, 1).cpu().numpy()
    first, hold = grade(rows, sim.body, pose)
    return pose, first, hold


def error(sim, state, g, u):
    shape = u.shape
    _, _, q = sim.rollout(*state, u.reshape(-1, *shape[-2:]), final=True)
    d = sim.center_pose(q).view(len(g), -1, 3) - g[:, None]
    a = d[..., 2:]
    return torch.cat((d[..., :2] / POSITION, torch.atan2(a.sin(), a.cos()) / ANGLE), -1)


def select(x, ids):
    return x.gather(1, ids[..., None, None].expand(-1, -1, *x.shape[-2:]))


def rank(residual):
    d = residual[..., :2].norm(dim=-1)
    angle = residual[..., 2].abs()
    return torch.maximum(d, angle) + 0.017 * (d + angle)


def changes(parents, t):
    """Temporally shift a stroke, exchange blocks or perturb contiguous controls."""
    b, k, h, _ = parents.shape
    n = TRIALS * k

    def r(*extras):
        return torch.rand(b, n, *extras, device=parents.device)

    a = parents.repeat(1, TRIALS, 1, 1)
    other = select(parents, (r() * k).long())
    second = select(parents, (r() * k).long())
    tick = torch.arange(h, device=parents.device)[None, None, :, None]
    i, j = r(1, 1) * h, r(1, 1) * h
    mid = (tick >= i.floor()) & (tick < (i + 1 + 0.64 * j))
    chosen = r(1, 1)
    span = torch.where(chosen < 0.48, mid, (tick >= i.floor()) | (chosen > 0.75))
    # A central time difference approximates translating an interior
    # stroke. Clipping at the command limits can change the impulse.
    prev = torch.cat((a[:, :, :1], a[:, :, :-1]), 2)
    nxt = torch.cat((a[:, :, 1:], a[:, :, -1:]), 2)
    delta = (nxt - prev) * r(1, 2)
    exchange = other - second
    amp = (0.001 + 0.63 * r(1, 1) ** 2) * (1 - 0.84 * ((t % 24) / 24))
    noise = torch.randn_like(a)
    smooth = torch.nn.functional.interpolate(
        noise[:, :, :5].reshape(-1, 5, 2).transpose(1, 2),
        size=h,
        mode="linear",
        align_corners=False,
    )
    smooth = smooth.transpose(1, 2).reshape_as(noise)
    s = r(1, 1)
    varied = a * (1 + torch.where(r(1, 1) < 0.33, 0.4 * r(1, 2), 0.0)) + amp * torch.where(
        s < 0.46, noise, smooth
    )
    child = torch.where(s < 0.20, a + amp * delta * 3, varied)
    child = torch.where(s > 0.79, a + (r(1, 1) + 0.14) * exchange + 0.15 * amp * noise, child)
    child = torch.where(s > 0.958, other, child)
    child = torch.where(span, child, a).clamp(-1, 1)
    return torch.cat([parents, child[:, k:]], 1)


def tangent(sim, state, goal, parents, turn):
    """Estimate the 3-by-2H terminal sensitivity and try bounded least squares.

    Perturb saturated coordinates inward. Large perturbations can reveal
    alternate contacts. Local linearization is only a proposal mechanism.
    """
    b, k, h, _ = parents.shape
    a = parents.flatten(2)
    dim = 2 * h
    steps = (0.001, 0.025, 0.10, 0.005, 0.052, 0.24)
    eps = steps[(turn // 3) % len(steps)]
    dx = torch.where(a >= 0, -eps, eps)
    grid = a[:, :, None] + torch.diag_embed(dx)
    trial = torch.cat([a[:, :, None], grid], 2)
    f = error(sim, state, goal, trial.reshape(b, -1, h, 2)).view(b, k, dim + 1, 3)
    j = (f[:, :, 1:] - f[:, :, :1]) / dx[..., None]
    # Angular wrap can create a misleadingly large local derivative.
    j = torch.where(j.abs() < 100.0, j, 0.0)
    scale = torch.tensor([0.08, 0.4, 2.0, 10.0], device=a.device)[None, None, :, None, None]
    eye = torch.eye(3, device=a.device)
    jt = j[:, :, None]
    residual = f[:, :, 0, None, :, None]
    dest = a[:, :, None, :, None]
    estimate = dest
    for t in range(3):
        e = residual + jt.transpose(-1, -2) @ (estimate - dest)
        gradient = jt @ e
        blocked = ((estimate >= 0.999) & (gradient <= 0)) | ((estimate <= -0.999) & (gradient >= 0))
        free = torch.where(blocked, 0.0, jt)
        gram = free.transpose(-1, -2) @ free + scale * eye
        v = torch.linalg.solve_ex(gram, e)[0]
        estimate = (estimate - free @ v).nan_to_num().clamp(-1, 1)
    alpha = torch.tensor([0.23, 0.55, 1.0, 1.5], device=a.device)[None, None, None, :, None]
    proposal = dest[..., 0][:, :, :, None] + alpha * (estimate - dest)[..., 0][:, :, :, None]
    return proposal.clamp(-1, 1).reshape(b, -1, h, 2)


def choose(u, cost, turn):
    elite = cost.topk(WIDTH, 1, largest=False).indices
    if turn < 0:
        return select(u, elite)
    # Keep one winner per parent for some lineages, letting the others
    # migrate to a better basin. Reshuffle as finite differences are added.
    local = cost[:, : WIDTH * TRIALS].view(len(cost), TRIALS, WIDTH)
    wins, idx = local.min(1)
    m = WIDTH // 2 if turn % 12 >= 4 else WIDTH - 3
    routes = wins.topk(m, 1, largest=False).indices
    preserve = idx.gather(1, routes) * WIDTH + routes
    return select(u, torch.cat([elite[:, : WIDTH - m], preserve], 1))


def improve(sim, rows, initial, rounds):
    device = initial.device
    state = sim.scene(rows[:, 0])
    g = torch.as_tensor(rows[:, 1, 2:].copy(), device=device)
    start = rank(error(sim, state, g, initial))
    current = choose(initial, start, -1)
    best = stop(current[:, 0])
    best_err = start.amin(1)
    found = torch.zeros(len(g), dtype=torch.bool, device=device)
    for t in range(rounds):
        u = changes(current, t)
        if t % 3 == 0:
            u = torch.cat((u, tangent(sim, state, g, current, t)), 1)
        cost = rank(error(sim, state, g, u))
        current = choose(u, cost, t)
        val = cost.amin(1)
        if (t + 1) % 12 == 0 or t + 1 == rounds:
            attempt = stop(current[:, 0])
            pose, _, hold = shoot(sim, rows, attempt)
            success = torch.as_tensor(hold > 0, device=device)
            update = (~found) & ((val <= best_err) | success)
            best = torch.where(update[:, None, None], attempt, best)
            best_err = torch.where(update, val, best_err)
            found |= success
            if bool(found.all()):
                break
    return best, best_err


def replay(body, cases, rec, prior):
    from experiments.transfer.scene import Simulator

    for h in range(START, END + 1):
        d = h - START
        keep = np.flatnonzero(rec["tried"][:, d])
        if not len(keep):
            continue
        u = rec["actions"][keep, d, : h + HOLD - 1]
        require(np.abs(u).max() <= 1 and np.isfinite(u).all(), "Action range")
        pose, first, hold = shoot(
            Simulator(body, len(keep), "cuda"),
            cases[keep],
            torch.as_tensor(u.copy(), device="cuda"),
        )
        require(
            np.array_equal(pose, rec["pose"][keep, d, : h + HOLD - 1]), "Exact simulator replay"
        )
        for y, key in ((first, "first"), (hold, "hold")):
            require(np.array_equal(y, rec[key][keep, d]), "Full grading")
    require(np.array_equal(rec["prior"], prior), "Archive labels")


def solve(body, cases, catalog, rgb, prior, known, ids, j):
    from experiments.transfer.scene import Simulator

    n = len(cases)
    num = END - START + 1
    shape = (n, num)
    data = dict(
        ids=ids,
        rgb=rgb,
        prior=prior,
        tried=np.zeros(shape, bool),
        actions=np.zeros((*shape, END + HOLD - 1, 2), np.float32),
        pose=np.zeros((*shape, END + HOLD - 1, 3), np.float32),
        first=np.full(shape, -1, np.int32),
        hold=np.full(shape, -1, np.int32),
    )
    active = np.arange(n)
    pool = torch.as_tensor(catalog, device="cuda")
    for h in range(START, END + 1):
        if not len(active):
            break
        idx = h - START
        steps = h + HOLD - 1
        data["tried"][active, idx] = True
        search = active if idx else np.flatnonzero(~prior)
        if len(search):
            torch.manual_seed(811744 + 100 * j + h)
            sim = Simulator(body, len(search), "cuda")
            initial = pool[search, :, :h]
            if idx:
                last = data["actions"][search, idx - 1, :h]
                prev = torch.as_tensor(last.copy(), device="cuda")
                # Try extending the strongest previous push, as well as
                # inserting the extra command in every possible position.
                x = torch.arange(h, device="cuda")
                slots = x[None, :] - (x[None, :] > x[:, None]).long()
                more = prev[:, slots]
                initial = torch.cat((initial, more), 1)
            optimized, _ = improve(sim, cases[search], initial, 192 if idx == 0 else 48)
            data["actions"][search, idx, :steps] = optimized.cpu().numpy()
        if not idx:
            data["actions"][prior, idx, :steps] = known[prior]
        u = torch.as_tensor(data["actions"][active, idx, :steps].copy(), device="cuda")
        pose, first, hold = shoot(Simulator(body, len(active), "cuda"), cases[active], u)
        data["pose"][active, idx, :steps] = pose
        data["first"][active, idx] = first
        data["hold"][active, idx] = hold
        if not idx:
            require((hold[prior] > 0).all(), "Existing witness failed")
        active = active[hold < 0]
    return data


@torch.no_grad()
def run(root, directory, limit, verify_only):
    torch.set_num_threads(2)
    directory.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    total = np.zeros(3 + END - START + 1, dtype=int)
    for j, (body, tasks) in enumerate(inputs(DRAW)):
        if limit is not None and j >= limit:
            break
        p = directory / f"trial{j:02d}.npz"
        ids, catalog, rgb, prior, known = archive(root, j)
        cases = tasks[ids]
        if not p.exists():
            require(not verify_only, "Absent file")
            rec = solve(body, cases, catalog, rgb, prior, known, ids, j)
            with p.with_suffix(".tmp").open("wb") as tmp:
                np.savez_compressed(tmp, **rec)
            p.with_suffix(".tmp").replace(p)
        with np.load(p, allow_pickle=False) as f:
            data = dict(f)
        require(np.array_equal(ids, data["ids"]) and np.array_equal(rgb, data["rgb"]), "Archive")
        replay(body, cases, data, prior)
        total += np.r_[len(ids), rgb.sum(), prior.sum(), (data["hold"] > 0).sum(0)]
        print(j, total.tolist(), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--verify-only", action="store_true")
    run(**vars(parser.parse_args()))
