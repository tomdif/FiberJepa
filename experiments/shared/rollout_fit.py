"""Refine only the local predictor, keeping draws paired across four objectives."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from fiber.shared.tracker import load

from .challenge import digest
from .loop_bench import metadata
from .loop_bench import path as parent
from .rollout_loss import objective
from .transcript import DOCS, FITS, check, sha

DIR = Path("models/rollout")
HOME = DOCS / "rollout"
STEPS = 4096
BATCH = 256
SLOTS = 32
RATE = 0.00006
MODES = ("restart", "carry", "restart_extra", "carry_extra")
KEY = "lens.local."


def file(k, s):
    return DIR / f"{k}_{s}.pt"


def plan(seed, sizes, n, extra):
    """Precompute all random inputs, including the teacher's visibility masks."""
    check(len(sizes) == 4 and min(sizes) > 0 and extra > 0, "Source sizes")
    rng = np.random.default_rng(5387824 + seed)
    draws = [rng.integers(count, size=(n, BATCH // 4)) for count in sizes]
    replacement = rng.integers(extra, size=(n, SLOTS))
    seen = rng.random((n, BATCH, 25), dtype=np.float32) > 0.3
    return np.stack(draws, axis=1), replacement, seen


def sources():
    return {
        str(f): digest(f)
        for f in (
            *[
                Path("experiments/shared") / (m + ".py")
                for m in ("rollout_frames", "rollout_loss", "rollout_fit", "roles", "data")
            ],
            *[
                Path("fiber/shared") / (m + ".py")
                for m in ("interaction", "local", "roles", "parts")
            ],
            HOME / "design.md",
        )
    }


class Windows:
    def __init__(self, seed, device, n, extra, smoke):
        from .data import TASKS, signature
        from .roles import Data
        from .rollout_frames import COUNT, LEDGER, windows

        self.extra = extra
        self.device = device
        guide = torch.load("models/shared/shared_full_0.pt", map_location="cpu", weights_only=True)
        self.archive = a = Data(device, guide["data"])
        check(TASKS == ("tworoom", "reacher", "cube", "pusht"), "Training order")
        teacher = torch.load(
            f"models/shared/roles_{seed}.pt", map_location="cpu", weights_only=True
        )
        check(a.sha == teacher["signatures"], "Changed input features")
        self.roles = teacher["model"]
        if extra:
            raw = windows()
            self.colors = torch.as_tensor(raw["y"], device=device)
            self.moves = torch.as_tensor(raw["commands"], device=device)
        sizes = [len(ix) for ix in a.windows]
        z, replace, mask = plan(seed, sizes, n, COUNT)
        self.audit = dict(
            features=a.sha,
            windows=sizes,
            sampled=signature(z),
            replace=signature(replace),
            retain=signature(mask),
            extra=digest(LEDGER) if extra else None,
        )
        self.ix = torch.cat(
            [v[torch.from_numpy(z[:, j]).to(device)] for j, v in enumerate(a.windows)], 1
        )
        self.repl = torch.as_tensor(replace, device=device)
        self.mask = torch.as_tensor(mask, device=device)
        self.inp = tuple(q[0].clone() for q in (self.ix, self.repl, self.mask))

    def prepare(self, i):
        for a, b in zip(self.inp, (self.ix, self.repl, self.mask), strict=True):
            a.copy_(b[i])

    def sample(self):
        ix, replace, mask = self.inp
        a = self.archive
        y = a.x[ix[:, None] + a.m]
        u = a.u[ix[:, None] + a.t]
        if self.extra:
            y[-SLOTS:] = self.colors[replace]
            u[-SLOTS:, :5].zero_()
            u[-SLOTS:, 5:] = self.moves[replace]
        return (y, u[:, :5], u[:, 5:]), mask


def save(ckpt, net, desc, dest):
    values = net.state_dict()
    check(
        {k.removeprefix(KEY) for k in ckpt["model"] if k.startswith(KEY)} == set(values),
        "Local structure",
    )
    for k, v in values.items():
        check(torch.isfinite(v).all(), "Nonfinite final parameter")
        ckpt["model"][KEY + k] = v.detach().cpu()
    ckpt["step"] += STEPS
    ckpt["steps"] += STEPS
    ckpt["stages"]["rollout"] = STEPS
    ckpt["rollout_spec"] = desc
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as f:
        torch.save(ckpt, f)


def fit(mode, seed, device="cuda", smoke=False, eager=False):
    check(device == "cuda" or eager, "Graph device")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    continuous = mode.startswith("carry")
    extra = mode.endswith("_extra")
    n = 16 if smoke else STEPS
    dest = file(mode, seed)
    check(smoke or not dest.exists(), "Existing fit")
    startfile = parent("hindsight", seed)
    stamp = digest(startfile)
    check(stamp == metadata()[str(startfile)]["ckpt"], "Base model")
    tracker, _ = load(startfile)
    lens = tracker.lens
    roles = lens.roles.eval().requires_grad_(False)
    net = lens.local.train()
    check(sum(v.numel() for v in net.parameters()) == 102500, "Local size")
    data = Windows(seed, device, n, extra, smoke)
    check(all(torch.equal(v, data.roles[k]) for k, v in roles.state_dict().items()), "Role model")
    net.to(device)
    roles.to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=0.003, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, RATE, n, pct_start=0.1, cycle_momentum=False, final_div_factor=10
    )
    stats = torch.zeros(7, device=device)
    graph = None

    def learn():
        opt.zero_grad(set_to_none=True)
        examples, mask = data.sample()
        loss, metrics = objective(net, roles, examples, mask, continuous)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        stats[:6].add_(metrics)
        stats[6].add_(norm)

    trace = []
    previous = 0
    start = time.monotonic()
    for i in range(n):
        data.prepare(i)
        if eager or i < 6:
            learn()
        else:
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    learn()
            graph.replay()
        opt.step()
        sched.step()
        step = i + 1
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), list(net.parameters()), max(0.0125, 1 / step)
            )
        if step in (1, 6, 7, 16, n) or step % 256 == 0:
            row = (stats / (step - previous)).tolist()
            check(all(np.isfinite(q) and 0 <= q < 1e7 for q in row), "Numerical failure")
            trace.append([step, row])
            print(
                mode,
                seed,
                step,
                "loss",
                round(row[0], 5),
                "gradient",
                round(row[6], 4),
                "seconds",
                round(time.monotonic() - start, 3),
                flush=True,
            )
            previous = step
            stats.zero_()
    if smoke:
        print("smoke", sha(b"".join(v.detach().cpu().numpy().tobytes() for v in ema.parameters())))
        return
    desc = dict(
        mode=mode,
        seed=seed,
        parent=stamp,
        parameters=102500,
        updates=n,
        batch=BATCH,
        lr=RATE,
        slots=SLOTS if extra else 0,
        continuous=continuous,
        data=data.audit,
        trace=trace,
        sources=sources(),
        torch=str(torch.__version__),
        device=device,
        graph=not eager,
    )
    packet = torch.load(startfile, map_location="cpu", weights_only=True)
    save(packet, ema, desc, dest)
    print("Complete", dest, digest(dest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--seed", type=int, choices=FITS, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--eager", action="store_true")
    fit(**vars(parser.parse_args()))
