"""Matched training for the shared visual controller and direct control."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch

from fiber.shared.model import SharedFiber

from . import loss, plain
from .data import Mixture, check, digest
from .partition import training
from .plain import DEFAULT, SEEDS

VARIANTS = ("full", "blind", "actions", "plain")


def train(
    seed=0,
    steps=32000,
    batch=128,
    device="cuda",
    dest=DEFAULT,
    small=None,
    graph=True,
    variant="full",
):
    check(small is None or dest != DEFAULT, "Smoke tests use a scratch folder")
    check(not graph or device == "cuda", "Capturing requires CUDA")
    check(steps >= 20 and batch % 4 == 0 and batch > 0, "Training shape")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    sources = [
        "experiments/shared/data.py",
        "experiments/shared/fit.py",
        "experiments/shared/partition.py",
        "experiments/shared/develop.py",
        "experiments/shared/loss.py",
        "experiments/shared/plain.py",
        "fiber/shared/model.py",
        "fiber/data.py",
        "fiber/neural.py",
        "scripts/small_rgb.py",
    ]
    pins = {s: digest(s) for s in sources}
    dest.mkdir(exist_ok=True, parents=True)
    target = dest / f"shared_{variant}_{seed}.pt"
    check(not target.exists(), "Existing fit")
    data = Mixture(device, small=small, subset=training)
    if variant == "plain":
        net = plain.new()
        columns = plain.COLUMNS
        error = net.loss
        cfg = net.cfg
    else:
        net = SharedFiber()
        columns = loss.COLUMNS

        def error(*args, joint, variant):
            return loss.objective(net, *args, joint, variant)

        cfg = {"architecture": "SharedFiber"}
    net.to(device, memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    params = sum(p.numel() for p in net.parameters())
    rate = 0.0015
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.02, fused=device == "cuda")
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, rate, steps, pct_start=0.06, cycle_momentum=False, final_div_factor=25.0
    )

    def moving(model):
        return [v for v in model.state_dict().values() if v.dtype == torch.float32]

    teacher, current = moving(ema), moving(net)
    print("Training", params, variant, seed, steps, flush=True)
    elapsed = time.monotonic()
    sums = torch.zeros(len(columns), device=device)
    history = []

    def forward(joint):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            loss, terms = error(
                *data.sample(batch), joint=joint, variant="full" if variant == "plain" else variant
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        sums.add_(terms)

    i = last = 0
    for start, end, weight in ((0, int(steps * 0.15), 0.0), (int(steps * 0.15), steps, 0.2)):
        # A capture is a recording only. Replay exactly once for that update.
        recorded = None
        for i in range(start, end):
            if not graph or i - start < 5:
                forward(weight)
            else:
                if recorded is None:
                    recorded = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(recorded):
                        forward(weight)
                recorded.replay()
            opt.step()
            scheduler.step()
            with torch.no_grad():
                torch._foreach_lerp_(teacher, current, max(0.015, 1.0 / (i + 1)))
            if (i + 1) in (1, 10, 100, steps) or (i + 1) % 500 == 0:
                values = sums / (i + 1 - last)
                check(torch.isfinite(values).all(), "Divergence")
                report = dict(
                    through=i + 1,
                    terms=dict(zip(columns, values.tolist(), strict=True)),
                    seconds=round(time.monotonic() - elapsed, 3),
                )
                history.append(report)
                print(
                    "Step",
                    i + 1,
                    [round(t, 5) for t in values.tolist()],
                    report["seconds"],
                    flush=True,
                )
                last = i + 1
                sums.zero_()
            if (i + 1) == steps or (i + 1) % 4000 == 0:
                state = {name: v.cpu() for name, v in ema.state_dict().items()}
                record = dict(
                    model=state,
                    config=cfg,
                    parameters=params,
                    seed=seed,
                    steps=steps,
                    step=i,
                    variant=variant,
                    bs=batch,
                    lr=rate,
                    graph=graph,
                    precision="bfloat16" if device == "cuda" else "float32",
                    torch=str(torch.__version__),
                    data=data.records,
                    sources=pins,
                    small=small,
                    history=history,
                )
                tmp = target.with_suffix(".part")
                torch.save(record, tmp)
                tmp.replace(target)
        del recorded
    check(i + 1 == steps, "Missing updates")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=SEEDS, default=0)
    cli.add_argument("--steps", type=int, default=32000)
    cli.add_argument("--batch", type=int, default=128)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--no-graph", action="store_false", dest="graph")
    cli.add_argument("--small", type=int)
    cli.add_argument("--dest", type=Path, default=DEFAULT)
    cli.add_argument("--variant", choices=VARIANTS, default="full")
    args = cli.parse_args()
    if args.graph:
        # Warm-up and capture run on a non-default stream.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.default_stream())
        with torch.cuda.stream(s):
            train(**vars(args))
        s.synchronize()
    else:
        train(**vars(args))
