"""Paired continuations with direction, diversity and additional steps separated."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from fiber.shared.tracker import load
from fiber.silhouette import MODES, STEPS, validate

from . import silhouette_cache as cache
from . import v2_fit
from .challenge import digest
from .rollout_fit import BATCH, KEY, Windows
from .silhouette_loss import objective
from .transcript import FITS, check, read, sha

FOLDER = Path("models/silhouettes")
HOME = cache.HOME
RATE = 0.00018
SLOTS = 96


def file(k, s):
    check(k in MODES and s in FITS, "Condition")
    return FOLDER / f"{k}_{s}.pt"


def sources():
    p = [HOME / "training.md", HOME / "experience.md", v2_fit.MANIFEST]
    p.extend(
        Path("experiments/shared") / (name + ".py")
        for name in (
            "silhouette_cache",
            "silhouette_data",
            "silhouette_loss",
            "silhouette_fit",
            "rollout_loss",
            "rollout_fit",
            "rollout_frames",
            "data",
            "roles",
        )
    )
    p.extend(
        Path("fiber") / (name + ".py")
        for name in (
            "harmonic",
            "morphology",
            "shared/interaction",
            "shared/local",
            "shared/parts",
            "shared/roles",
        )
    )
    return {str(k): digest(k) for k in p}


def select(a):
    check(a.shape[0] == 256, "Expected 64 draws per archive")
    return torch.cat((a[:32], a[64:96], a[128:160], a[192:]), 0)


class Mixture:
    def __init__(self, seed, device, n, mode, smoke):
        from .data import pad, signature

        self.source = Windows(seed, device, n, True, smoke)
        self.roles = self.source.roles
        proof = None
        if mode == "repeat":
            self.colors, self.actions = self.source.colors, self.source.moves
        elif smoke:
            from .silhouette_data import path

            self.colors = torch.as_tensor(np.array(cache.features(0)), device=device)
            with np.load(path(0), allow_pickle=False) as sample:
                self.actions = torch.as_tensor(pad(sample["commands"]), device=device)
        else:
            y, u = cache.windows()
            self.colors = torch.as_tensor(y, device=device)
            self.actions = torch.as_tensor(u, device=device)
            proof = digest(cache.LOG)
        count = len(self.colors)
        check(
            self.colors.shape == (count, 26, 24, 10) and self.actions.shape == (count, 25, 5),
            "Extra samples",
        )
        # The same underlying uniforms index either collection. The two conditions
        # using the varied bodies receive identical complete batches in every step.
        draw = np.random.default_rng(61435617 + seed).random((n, SLOTS))
        indices = (draw * count).astype(np.int64)
        self.index = torch.as_tensor(indices, device=device)
        self.current = self.index[0].clone()
        self.audit = dict(
            original=self.source.audit,
            collection=proof,
            pool=count,
            slots=SLOTS,
            uniform=signature(draw),
            rows=signature(indices),
        )

    def prepare(self, i):
        self.source.prepare(i)
        self.current.copy_(self.index[i])

    def sample(self):
        (y, h, u), mask = self.source.sample()
        frames = torch.cat((select(y), self.colors[self.current]))
        history = torch.cat((select(h), torch.zeros_like(h[:SLOTS])))
        commands = torch.cat((select(u), self.actions[self.current]))
        return (frames, history, commands), mask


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
    ckpt["stages"]["shape"] = STEPS
    ckpt["shape_spec"] = desc
    validate(ckpt)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as f:
        torch.save(ckpt, f)


def fit(mode, seed, device="cuda", smoke=False, eager=False):
    check(device == "cuda" or eager, "Graph device")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    signed = mode == "signed"
    n = 16 if smoke else STEPS
    dest = file(mode, seed)
    check(smoke or not dest.exists(), "Existing fit")
    startfile = v2_fit.path(seed)
    stamp = digest(startfile)
    check(stamp == read(v2_fit.MANIFEST)["weights"][str(startfile)]["ckpt"], "Base model")
    tracker, _ = load(startfile)
    lens = tracker.lens
    roles = lens.roles.eval().requires_grad_(False)
    net = lens.local.train()
    check(sum(v.numel() for v in net.parameters()) == 102500, "Local size")
    data = Mixture(seed, device, n, mode, smoke)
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
        loss, metrics = objective(net, roles, examples, mask, signed)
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
        if step in (1, 6, 7, 16, n) or step % 512 == 0:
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
        slots=SLOTS,
        signed=signed,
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
