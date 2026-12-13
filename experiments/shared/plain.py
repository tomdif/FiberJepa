"""Direct control for a single pixel model shared across four environments."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch

from fiber.neural import NeuralFiber

from .data import BLOCK, DIM, Mixture, check, digest

SEEDS = (0, 42, 3072)
DEFAULT = Path("models/shared")
COLUMNS = ("loss", "anchor", "track", "predict", "inverse", "short", "regularization", "closed")


def new():
    model = NeuralFiber(na=DIM, nc=3, nz=128, width=384, block=BLOCK, unit=5.0)
    # Identical normalization, including zero padding, for every example.
    model.scale.fill_(0.4)
    model.action_bias.zero_()
    return model


def train(
    seed=0,
    steps=24000,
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
        "experiments/shared/plain.py",
        "fiber/data.py",
        "fiber/neural.py",
        "scripts/small_rgb.py",
    ]
    pins = {s: digest(s) for s in sources}
    dest.mkdir(exist_ok=True, parents=True)
    target = dest / f"plain_{variant}_{seed}.pt"
    check(not target.exists(), "Existing fit")
    data = Mixture(device, small=small)
    net = new().to(device)
    net.obs.tower.to(memory_format=torch.channels_last)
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
    sums = torch.zeros(len(COLUMNS), device=device)
    history = []

    def forward(joint):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            loss, terms = net.loss(*data.sample(batch), joint=joint, variant=variant)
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
                    terms=dict(zip(COLUMNS, values.tolist(), strict=True)),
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
                    config=net.cfg,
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
    cli.add_argument("--steps", type=int, default=24000)
    cli.add_argument("--batch", type=int, default=128)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--no-graph", action="store_false", dest="graph")
    cli.add_argument("--small", type=int)
    cli.add_argument("--dest", type=Path, default=DEFAULT)
    cli.add_argument("--variant", choices=("full", "inverse", "aligned"), default="full")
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
