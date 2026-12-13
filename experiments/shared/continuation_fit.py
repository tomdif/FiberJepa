"""Learn when to continue contact from windows of the same 25-command paths."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from fiber.path_prior import PathPrior, condition
from fiber.shared.interaction import rotate_back
from fiber.shared.tracker import load

from . import loop_bench
from .data import check, digest, signature
from .loop_fit import PART, Augment
from .prior_fit import BATCH, FOLDER, LENGTHS, STEPS, Pool
from .rollout_frames import COUNT, LEDGER, SPAN, windows
from .transcript import FITS

MODES = ("start", "masked", "finish")
DEST = Path("models/continuation")
SLICES = (10, 15, 20)


def expected(s):
    f = loop_bench.path("hindsight", s)
    return loop_bench.metadata()[str(f)]["prior_spec"]["intervention"]


def schedule(seed):
    """A private stream never changes the other archive draws or model noise."""
    rng = np.random.default_rng(92715263 + seed)
    check(STEPS % len(LENGTHS) == 0, "Nonuniform training")
    return rng.integers(0, COUNT, size=(len(SLICES), STEPS // len(LENGTHS), PART), dtype=np.int64)


def section(mode, n, track, moves):
    if mode not in MODES or n not in SLICES:
        raise ValueError("Unknown portion of path")
    if track.shape[1] != SPAN + 1 or moves.shape[1] != SPAN:
        raise ValueError("Misaligned observations and commands")
    a = 0 if mode == "start" else SPAN - n
    prior = moves[:, a - 1 : a] if mode == "finish" else torch.zeros_like(moves[:, :1])
    return track[:, a], track[:, a + n], moves[:, a : a + n], prior


def example(sample, basis, k):
    x, y, u, past = sample
    scale = x[:, 6:7].clamp(0.07, 0.5)
    kernel = x[:, 9:].reshape(len(x), 5, 2)
    recent = (past @ kernel).squeeze(1)
    ctx = condition(x[:, :6], y[:, :6], recent, scale, x[:, 7:8], torch.full_like(scale, u.size(1)))
    coeff = (basis @ u) @ kernel
    target = rotate_back(coeff, x[:, None, 4:6]) / scale[:, None]
    if k > len(basis):
        target = torch.nn.functional.pad(target, (0, 0, 0, k - len(basis)))
    weight = 0.002 + (x[:, 8:9] * y[:, 8:9]).sqrt()
    return ctx, target, weight


class Segments:
    def __init__(self, pool, roles, seed, mode):
        self.base = Augment(pool, roles, seed, "hindsight")
        data = windows()
        indices = schedule(seed)
        self.used = dict.fromkeys(SLICES, 0)
        self.draw = torch.from_numpy(indices).to(pool.device)
        self.mode = mode
        self.audit = dict(
            **self.base.audit,
            schedule=signature(indices),
            frames=digest(LEDGER),
            sections=list(SLICES),
            previous=mode == "finish",
            sampling=digest("experiments/shared/loop_fit.py"),
        )
        self.moves = torch.from_numpy(data["commands"]).to(pool.device)
        y = torch.from_numpy(data["y"]).flatten(0, 1)
        self.track = torch.cat(
            [Pool.pack(roles, v.to(pool.device)) for v in y.split(8192)]
        ).reshape(COUNT, SPAN + 1, -1)
        ids = torch.from_numpy(data["index"]).to(pool.device)
        check(torch.equal(self.moves, self.base.moves[ids, :SPAN]), "Changed requests")
        check(torch.isfinite(self.track).all(), "Frame encoding")
        # Different final partial batch sizes can change GEMM accumulation.
        # Hold up both ends to the original packed measurement as a separate check.
        difference = (self.track[:, [0, -1]] - self.base.pair[ids]).abs().amax()
        self.audit["endpoint_peak"] = float(difference)
        check(self.audit["endpoint_peak"] < 1e-4, "Changed visual measurement")

    @torch.no_grad()
    def sample(self, n):
        original = self.base.sample(n)
        if n not in SLICES:
            return original
        ids = self.draw[SLICES.index(n), self.used[n]]
        self.used[n] += 1
        chosen = section(self.mode, n, self.track[ids], self.moves[ids])
        replacement = example(chosen, self.base.pool.delta[n], self.base.pool.k)
        i = 2 * PART * self.base.index
        for full, change in zip(original, replacement, strict=True):
            check(full[i : i + PART].shape == change.shape, "Unexpected slot shape")
            full[i : i + PART] = change
        return original


def fit(mode, seed, device, dest, smoke=False):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    child = dest / f"{mode}_{seed}.pt"
    check(smoke or not child.exists(), "Previous fit")
    path = FOLDER / f"mobility_{seed}.pt"
    parent = torch.load(path, map_location="cpu", weights_only=True)
    ref = FOLDER / f"prior_{seed}.pt"
    model0 = torch.load(ref, map_location="cpu", weights_only=True)
    spec = model0["prior_spec"]
    check(
        parent["seed"] == seed
        and spec["seed"] == seed
        and spec["parent"] == digest(path)
        and spec["training"] == digest("experiments/shared/prior_fit.py")
        and spec["network"] == digest("fiber/path_prior.py"),
        "Training source",
    )
    roles = load(path)[0].lens.roles.to(device).requires_grad_(False).eval()
    pool = Pool(roles, parent, FOLDER / f"shared_full_{seed}.pt", seed, device)
    net = PathPrior().to(device)
    pool.setup(net.k)
    # Consume the original normalization draws for a matched stream, then use
    # the exact coefficients in the existing fit. No network tensors are inherited.
    with torch.no_grad():
        for n in LENGTHS * 2:
            pool.sample(n, 4096)
        net.scale.copy_(model0["path_prior"]["scale"])
        initial = signature(
            torch.cat([v.detach().flatten().cpu() for v in net.parameters()]).numpy()
        )
        augment = Segments(pool, roles, seed, mode)
    check(
        spec["parameters"] == sum(p.numel() for p in net.parameters())
        and spec["steps"] == STEPS
        and spec["bs"] == BATCH,
        "Budget",
    )
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0009, weight_decay=0.004, fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0009, STEPS, pct_start=0.08, cycle_momentum=False, final_div_factor=8.0
    )
    order = np.random.default_rng(28329 + seed)
    total = 18 if smoke else STEPS
    t = time.perf_counter()
    meter = torch.zeros((), device=device)
    log = []
    check(initial == expected(seed)["initial"], "Initialization differs from earlier fit")
    print(mode, seed, initial, flush=True)
    for step in range(1, total + 1):
        if (step - 1) % len(LENGTHS) == 0:
            blocks = order.permutation(LENGTHS)
        n = int(blocks[(step - 1) % len(LENGTHS)])
        opt.zero_grad(set_to_none=True)
        loss = net.objective(*augment.sample(n))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), list(net.parameters()), max(0.004, 1.0 / step)
            )
            meter += loss
        if step % 500 == 0 or step == total:
            score = float(meter) / (step - (log[-1][0] if log else 0))
            check(np.isfinite(score), "Nonfinite loss")
            log.append((step, score))
            meter.zero_()
            print(mode, seed, step, round(score, 6), round(time.perf_counter() - t, 1), flush=True)
    if smoke:
        return
    check(set(augment.used.values()) == {STEPS // len(LENGTHS)}, "Slice counts")
    state = {k: v.detach().cpu() for k, v in ema.state_dict().items()}
    check(all(torch.isfinite(x).all() for x in state.values()), "Weights")
    info = dict(
        spec,
        training=digest(__file__),
        shapes=pool.audit,
        loss=log,
        intervention=dict(
            mode=mode, initial=initial, baseline=digest(ref), slots=PART, **augment.audit
        ),
    )
    dest.mkdir(exist_ok=True, parents=True)
    with child.open("xb") as f:
        torch.save({**parent, "prior_spec": info, "path_prior": state}, f)
    print("Stored", child, digest(child), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=MODES)
    cli.add_argument("--seed", type=int, choices=FITS, required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--dest", type=Path, default=DEST)
    cli.add_argument("--smoke", action="store_true")
    fit(**vars(cli.parse_args()))
