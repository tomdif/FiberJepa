"""Fit one conditional path distribution to the existing four archives.

Use only the training records and color measurements verified against the
parent. Sample equally by source. Within an example, the fixed attention
model gives greater weight to motion it can predict from commands.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from fiber.path_prior import PathPrior, basis, condition
from fiber.shared.interaction import rotate_back, shape
from fiber.shared.lens import reliability
from fiber.shared.roles import choose, pose
from fiber.shared.tracker import load

from .data import TASKS, check, digest, signature
from .transcript import FITS

LENGTHS = (10, 15, 20, 25, 30, 40, 50, 60, 75)
STEPS = 18000
BATCH = 1536
FOLDER = Path("models/shared")
CACHE = Path("scratch/parts")


def candidates(rows, valid, n):
    """Retain a continuous run of legal 25-action windows for longer segments."""
    span = max(0, n - 25)
    if span:
        # A missed integer inside the packed valid-start sequence signals
        # an episode boundary even for consecutive full archive episodes.
        starts = valid[:-span][valid[span:] - valid[:-span] == span]
    else:
        starts = valid.copy()
    check(
        len(starts) > 0 and np.array_equal(rows[starts] + n, rows[starts + n]), "Episode boundaries"
    )
    return starts


class Pool:
    def __init__(self, roles, parent, global_fit, seed, device):
        self.device = device
        packet = torch.load(global_fit, map_location="cpu", weights_only=True)
        ref = torch.load(FOLDER / f"roles_{seed}.pt", map_location="cpu", weights_only=True)
        self.sets = {n: [] for n in LENGTHS}
        self.audit = {}
        self.track = []
        self.delta = {}
        self.frames = {}
        self.kernels = {}
        self.actions = []
        base = 0
        for task in TASKS:
            cfg = packet["data"][task]
            with np.load(CACHE / (task + ".npz"), allow_pickle=False) as f:
                y, a, r, v = [f[k] for k in ("y", "actions", "rows", "valid")]
                check(f["source"].tobytes().hex() == digest("fiber/shared/parts.py"), "Image code")
            check(
                ref["signatures"][task] == signature(y)
                and cfg["action_sha256"] == signature(a)
                and cfg["source_rows"] == signature(r)
                and cfg["window_rows"] == signature(r[v]),
                "Training cache",
            )
            stats = {}
            for n in LENGTHS:
                start = candidates(r, v, n)
                stats[str(n)] = len(start)
                self.sets[n].append(torch.from_numpy(start + base).long().to(device))
            features = torch.from_numpy(y).to(device)
            records = [self.pack(roles, record) for record in features.split(8192)]
            values = torch.cat(records)
            self.track.append(values)
            self.actions.append(torch.from_numpy(a).to(device))
            self.audit[task] = dict(
                sha=ref["signatures"][task],
                frames=len(r),
                windows=stats,
                mean_reliability=float(values[v, 8].mean().item()),
            )
            print(
                task,
                len(r),
                stats["75"],
                round(self.audit[task]["mean_reliability"], 5),
                flush=True,
            )
            base += len(r)
        self.track = torch.cat(self.track)
        self.actions = torch.cat(self.actions)
        check(
            torch.isfinite(self.track).all() and torch.isfinite(self.actions).all(),
            "Training features",
        )
        check(parent["source"][global_fit.name] == digest(global_fit), "Unmatched parent")

    @staticmethod
    @torch.no_grad()
    def pack(roles, features):
        indices = roles.identify(features)
        pair = choose(features[:, None], indices)[:, 0]
        size = shape(pair)[:, :2]
        confidence = roles.confidence(features)
        weight = reliability(confidence) * (pair[..., 0].min(-1).values > 1.5)
        kernel = roles.kernel(features).reshape(len(pair), 3, 5, 2).sum(1)
        return torch.cat((pose(pair), size, weight[:, None], kernel.flatten(1)), dim=1)

    def setup(self, k):
        self.delta = {n: basis(n, k, self.device) * (n / 25.0) ** 0.5 for n in LENGTHS}
        self.frames = {n: torch.arange(n, device=self.device) for n in LENGTHS}
        self.k = k

    @torch.no_grad()
    def sample(self, n, bs):
        check(bs % len(TASKS) == 0, "Balanced batch")
        idx = torch.cat(
            [
                x[torch.randint(len(x), (bs // len(TASKS),), device=self.device)]
                for x in self.sets[n]
            ]
        )
        obs = self.track[idx]
        goal = self.track[idx + n]
        kernel = obs[:, 9:].reshape(bs, 5, 2)
        size = obs[:, 6:7].clamp(0.07, 0.5)
        recent = (self.actions[idx - 1, None] @ kernel).squeeze(1)
        ctx = condition(
            obs[:, :6], goal[:, :6], recent, size, obs[:, 7:8], torch.full_like(size, n)
        )
        u = self.actions[idx[:, None] + self.frames[n]]
        coeff = (self.delta[n] @ u) @ kernel
        local = rotate_back(coeff, obs[:, None, 4:6]) / size[:, None]
        target = torch.nn.functional.pad(local, (0, 0, 0, self.k - len(self.delta[n])))
        weight = 0.002 + (obs[:, 8:9] * goal[:, 8:9]).sqrt()
        return ctx, target, weight


def fit(seed, device, steps, bs, dest):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    child = dest / f"prior_{seed}.pt"
    check(not child.exists(), "Existing checkpoint")
    path = FOLDER / f"mobility_{seed}.pt"
    parent = torch.load(path, map_location="cpu", weights_only=True)
    check(parent["seed"] == seed, "Wrong seed")
    roles = load(path)[0].lens.roles.to(device).eval().requires_grad_(False)
    pool = Pool(roles, parent, FOLDER / f"shared_full_{seed}.pt", seed, device)
    net = PathPrior().to(device)
    pool.setup(net.k)
    with torch.no_grad():
        numer, denom = 0, 0
        for n in LENGTHS * 2:
            _, u, w = pool.sample(n, 4096)
            numer = numer + (u.square().mean(-1) * w).sum(0)
            denom = denom + w.sum()
        net.scale.copy_((numer / denom).sqrt().clamp_min(0.03)[:, None])
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    size = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=0.0009, weight_decay=0.004, fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0009, steps, pct_start=0.08, cycle_momentum=False, final_div_factor=8.0
    )
    order = np.random.default_rng(28329 + seed)
    print("Shared path distribution", seed, size, net.scale.cpu().flatten().tolist(), flush=True)
    meter = torch.zeros((), device=device)
    log = []
    t = time.perf_counter()
    for j in range(1, steps + 1):
        if (j - 1) % len(LENGTHS) == 0:
            blocks = order.permutation(LENGTHS)
        n = int(blocks[(j - 1) % len(LENGTHS)])
        opt.zero_grad(set_to_none=True)
        loss = net.objective(*pool.sample(n, bs))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), list(net.parameters()), max(0.004, 1.0 / j)
            )
            meter += loss
        if j % 500 == 0 or j == steps:
            score = float(meter) / (j - (log[-1][0] if log else 0))
            check(np.isfinite(score), "Nonfinite loss")
            log.append((j, score))
            meter.zero_()
            print(j, round(score, 6), round(time.perf_counter() - t, 1), flush=True)
    state = {k: v.detach().cpu() for k, v in ema.state_dict().items()}
    check(all(torch.isfinite(x).all() for x in state.values()), "Incomplete parameters")
    info = dict(
        seed=seed,
        steps=steps,
        bs=bs,
        parameters=size,
        shapes=pool.audit,
        parent=digest(path),
        training=digest(__file__),
        network=digest("fiber/path_prior.py"),
        lengths=list(LENGTHS),
        loss=log,
        config=net.config,
    )
    checkpoint = {**parent, "path_prior": state, "prior_spec": info}
    dest.mkdir(parents=True, exist_ok=True)
    with child.open("xb") as f:
        torch.save(checkpoint, f)
    print("Stored", child, digest(child), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=FITS, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--bs", type=int, default=BATCH)
    p.add_argument("--dest", type=Path, default=FOLDER)
    fit(**vars(p.parse_args()))
