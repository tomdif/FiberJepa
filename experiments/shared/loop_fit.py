"""Fit the unchanged Unified path distribution with two matched data interventions."""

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

from .data import TASKS, check, digest, pad, signature
from .loop_features import FILE, MANIFEST
from .loop_sources import HORIZONS, INDEX, TASK, N, inputs, unpack
from .prior_fit import BATCH, FOLDER, LENGTHS, STEPS, Pool
from .rare import features
from .transcript import FITS, read

MODES = ("rebalanced", "hindsight")
PART = BATCH // (2 * len(TASKS))
DEST = Path("models/hindsight")


class Augment:
    """Replace half of the relevant domain's slots. Leave the other stream intact."""

    def __init__(self, dataset, roles, seed, mode):
        self.mode = mode
        self.index = TASKS.index(TASK)
        self.pool = dataset
        self.device = dataset.device
        self.g = torch.Generator(device=self.device).manual_seed(67709 + seed)
        self.rows = {}
        self.cdf = {}
        self.audit = {}
        if mode == "rebalanced":
            for n in HORIZONS:
                src = dataset.sets[n][self.index]
                cos, _, trust = features(dataset.track[src], dataset.track[src + n])
                keep = (trust > 0.5) & (cos < 0.9)
                self.rows[n] = src[keep]
                check(len(self.rows[n]) > 0, "Insufficient turns")
                total = (1.0 - cos[keep]).pow(1.5).double().cumsum(0)
                self.cdf[n] = (total / total[-1]).float()
        else:
            check(mode == "hindsight", "Training comparison")
            doc = read(MANIFEST)
            check(
                digest(INDEX) == doc["draw"] and doc["source"] == digest("fiber/shared/parts.py"),
                "Data",
            )
            y = unpack(FILE)["y"]
            check(signature(y) == doc["features"], "Image measurements")
            raw = inputs()
            check(
                doc["fits"][str(seed)]["encoder"] == digest(FOLDER / f"mobility_{seed}.pt"),
                "Encoder",
            )
            self.audit.update(draw=digest(INDEX), images=digest(MANIFEST))
            x = torch.from_numpy(y).flatten(0, 1)
            self.pair = torch.cat(
                [Pool.pack(roles, v.to(self.device)) for v in x.split(8192)]
            ).reshape(N, 2, -1)
            self.moves = torch.from_numpy(pad(raw["commands"])).to(self.device)
            for n in HORIZONS:
                self.rows[n] = torch.as_tensor(
                    np.flatnonzero(raw["length"] == n), device=self.device
                )
        self.audit["pools"] = {str(n): len(a) for n, a in self.rows.items()}

    @torch.no_grad()
    def sample(self, n):
        batch = self.pool.sample(n, BATCH)
        if n not in HORIZONS:
            return batch
        r = torch.rand(PART, generator=self.g, device=self.device)
        ids = self.rows[n]
        if self.mode == "rebalanced":
            ix = torch.searchsorted(self.cdf[n], r).clamp_max(len(ids) - 1)
            selected = ids[ix]
            x = self.pool.track[selected]
            y = self.pool.track[selected + n]
            past = self.pool.actions[selected - 1, None]
            u = self.pool.actions[selected[:, None] + self.pool.frames[n]]
        else:
            selected = ids[(r * len(ids)).long()]
            x, y = self.pair[selected].unbind(1)
            u = self.moves[selected, :n]
            past = torch.zeros_like(u[:, :1])
        scale = x[:, 6:7].clamp(0.07, 0.5)
        k = x[:, 9:].reshape(PART, 5, 2)
        recent = (past @ k).squeeze(1)
        ctx = condition(x[:, :6], y[:, :6], recent, scale, x[:, 7:8], torch.full_like(scale, n))
        coeff = (self.pool.delta[n] @ u) @ k
        target = rotate_back(coeff, x[:, None, 4:6]) / scale[:, None]
        w = 0.002 + (x[:, 8:9] * y[:, 8:9]).sqrt()
        start = 2 * PART * self.index
        for regular, new in zip(batch, (ctx, target, w), strict=True):
            check(regular.shape[1:] == new.shape[1:], "Replacement")
            regular[start : start + PART] = new
        return batch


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
        augment = Augment(pool, roles, seed, mode)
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
    print(mode, seed, augment.audit, initial, flush=True)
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
