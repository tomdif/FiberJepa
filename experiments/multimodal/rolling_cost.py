"""Cost of one new joint observation plus a forecast. Synthetic inputs, same weights and times."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import RollingContext, Signal, load_checkpoint

from . import audit, latency, tables
from . import rolling_check as live
from .download import digest
from .robot_data import ensure

WIDTHS = (1, 2, 8, 32)
REQUESTS = (("state", 1), ("state", 4), ("state", 8), ("rgb", 8), ("audio", 8))
WARM = 10
STEPS = 100


def fixtures(device, n):
    gen = torch.Generator().manual_seed(783210)

    def binary(*shape):
        return torch.randint(0, 256, size=(1, n, *shape), generator=gen, dtype=torch.uint8).to(
            device
        )

    return dict(
        rgb=binary(64, 64, 3),
        wrist=binary(64, 64, 3),
        audio=binary(64, 64, 2),
        state=binary(6).float() / 64 - 2,
    )


@torch.inference_mode()
def compare(model, width, *, warm=WARM, steps=STEPS):
    device = next(model.parameters()).device
    total = width - 1 + warm + steps
    values = fixtures(device, total)
    source = {k: latency.sha(v) for k, v in values.items()}
    rng = np.random.default_rng(310908)
    ctx = RollingContext(model, capacity=width, max_age=width - 1)

    def signal(i, n):
        return {k: Signal(v[:, i + 1 - n : i + 1]) for k, v in values.items()}

    for i in range(width - 1):
        ctx.push(i, signal(i, 1))
    times = {"cached": [], "dense": []}
    delta = 0.0
    size = []
    for i in range(width - 1, total):

        def cached():
            return ctx.push(i, signal(i, 1)).predict(i, REQUESTS)

        def dense():
            return model(signal(i, width), REQUESTS)

        results = []
        methods = [("cached", cached), ("dense", dense)]
        for j in rng.permutation(2):
            kind, call = methods[j]
            ns, result = latency.timed(call, device)
            results.append(result)
            if i >= width - 1 + warm:
                times[kind].append(ns)
        size.append(ctx.tensor_bytes)
        gap = max(float((x - y).abs().max()) for x, y in zip(*results, strict=True))
        ensure(np.isfinite(gap) and gap <= live.TOL, "Different predictions")
        delta = max(delta, gap)
    ensure(len(set(size)) == 1, "Growing observation storage")
    return dict(
        width=width,
        tensor_bytes=size[0],
        max_abs=delta,
        inputs=source,
        timings={k: dict(ms=latency.moments(v), ns=v) for k, v in times.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=audit.MODELS / "unified_s0.pt")
    p.add_argument("--out", type=Path, default=live.DEST)
    p.add_argument("--device", type=torch.device, default="cpu")
    p.add_argument("--host", choices=latency.HARDWARE, default="apple")
    a = p.parse_args()
    audit.start()
    hardware = latency.hardware(a.device)
    ensure(latency.HARDWARE[a.host] in hardware, "Hardware name")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = load_checkpoint(a.model, device=a.device)
    results = []
    for w in WIDTHS:
        item = compare(model.model, w)
        print(
            w,
            [v["ms"]["median"] for v in item["timings"].values()],
            item["tensor_bytes"],
            item["max_abs"],
            flush=True,
        )
        results.append(item)
    path = a.out / ("cost_" + a.host + ".json")
    ensure(not path.exists(), "Use a new directory")
    tables.setfile(
        path,
        dict(
            weights=model.info["sha256"],
            device=hardware,
            torch=str(torch.__version__),
            code=digest(Path(__file__)),
            threads=torch.get_num_threads(),
            warm=WARM,
            trials=STEPS,
            results=results,
        ),
        True,
    )


if __name__ == "__main__":
    main()
