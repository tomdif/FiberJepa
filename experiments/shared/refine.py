"""Match initializer, example stream, update count and architecture across pair losses."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from fiber.shared.one import FiberOne

from .data import Mixture, check, digest
from .joint import COLUMNS, VARIANTS, objective
from .pair_data import RECEIPT, Routes
from .palette import PATH
from .partition import training
from .plain import DEFAULT, SEEDS


def floats(model):
    return [p for p in model.state_dict().values() if p.dtype == torch.float32]


def create(parent, device):
    data = torch.load(parent, map_location="cpu", weights_only=True)
    check(
        data["variant"] == "full"
        and data["small"] is None
        and data["steps"] == data["step"] + 1 == 32000,
        "Parent provenance",
    )
    colors = json.loads(PATH.read_bytes())["centers"]
    model = FiberOne(colors)
    model.inherit(data["model"])
    model.to(device, memory_format=torch.channels_last)
    return model, data


def train(
    seed=0,
    parent_seed=0,
    variant="paired",
    batch=96,
    pairs=16,
    updates=16000,
    device="cuda",
    small=None,
    dest=DEFAULT,
    graph=True,
    receipt=RECEIPT,
):
    check(not graph or device == "cuda", "Use CUDA graphs only on CUDA")
    check(small is None or dest != DEFAULT, "Smoke test destination")
    check(updates >= 100 and batch % 4 == pairs % 4 == 0 and min(batch, pairs) > 0, "Batch shape")
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    dest.mkdir(exist_ok=True, parents=True)
    target = dest / f"one_{variant}_{parent_seed}_{seed}.pt"
    parent = DEFAULT / f"shared_full_{parent_seed}.pt"
    check(not target.exists(), "Existing model")
    sources = [
        Path("experiments/shared") / (k + ".py")
        for k in ("refine", "joint", "palette", "pairs", "pair_data", "data", "loss", "partition")
    ]
    sources += [Path("fiber/shared") / (k + ".py") for k in ("one", "color", "model", "planner")]
    sources += [Path("fiber/neural.py"), PATH, parent]
    if small is None:
        sources.append(receipt)
    pins = {str(k): digest(k) for k in sources}
    net, pre = create(parent, device)
    data = Mixture(device, small=small, subset=training)
    if small is None:
        check(pre["data"] == data.records, "Different demonstration pool")
    extra = Routes(device, small=small is not None, receipt=receipt)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    teacher, current = floats(ema), floats(net)
    size = sum(p.numel() for p in net.parameters())
    print("Refine", size, seed, parent_seed, variant, batch, pairs, updates, flush=True)
    # Reset after all initialization, including setup of the data caches.
    torch.manual_seed(8176000 + seed)
    lr = 5e-4
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.02, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, updates, pct_start=0.08, cycle_momentum=False, final_div_factor=20.0
    )
    counter = torch.zeros(len(COLUMNS), device=device)
    strength = torch.zeros((), device=device)
    audit = torch.zeros(6, device=device, dtype=torch.float32)
    history = []
    initial = time.monotonic()

    def forward():
        opt.zero_grad(set_to_none=True)
        demo = data.sample(batch)
        twin = extra.sample(pairs)
        # Log a checksum of each data stream to detect treatment drift.
        audit.add_(torch.stack([v[:2].float().sum() for v in (*demo, *twin)]))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            loss, terms = objective(net, demo, twin, variant, strength)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        counter.add_(terms)

    start = 0
    capture = None
    for i in range(updates):
        strength.fill_(min(1.0, (i + 1) / (0.12 * updates)))
        if not graph or i < 8:
            forward()
        else:
            if capture is None:
                capture = torch.cuda.CUDAGraph()
                with torch.cuda.graph(capture):
                    forward()
            capture.replay()
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(teacher, current, max(0.02, 1.0 / (i + 1)))
        step = i + 1
        if step in (1, 10, 100, updates) or step % 500 == 0:
            values = counter / (step - start)
            check(torch.isfinite(values).all(), "Nonfinite objective")
            metric = dict(
                through=step,
                terms=dict(zip(COLUMNS, values.tolist(), strict=True)),
                probe=audit.tolist(),
                seconds=round(time.monotonic() - initial, 3),
            )
            history.append(metric)
            peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
            print(
                "Step",
                step,
                [round(v, 5) for v in values.tolist()],
                metric["seconds"],
                round(peak, 2),
                flush=True,
            )
            counter.zero_()
            audit.zero_()
            start = step
        if step == updates or step % 4000 == 0:
            state = {k: v.detach().cpu() for k, v in ema.state_dict().items()}
            packet = dict(
                model=state,
                seed=seed,
                parent_seed=parent_seed,
                parent_sha256=digest(parent),
                variant=variant,
                bs=batch,
                pairs=pairs,
                config={"architecture": "FiberOne"},
                parameters=size,
                steps=updates,
                step=i,
                small=small,
                lr=lr,
                graph=graph,
                sources=pins,
                torch=str(torch.__version__),
                data=data.records,
                interventions=extra.records,
                history=history,
            )
            tmp = target.with_suffix(".part")
            torch.save(packet, tmp)
            tmp.replace(target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=SEEDS, default=0)
    cli.add_argument("--parent-seed", type=int, choices=SEEDS, default=0)
    cli.add_argument("--variant", choices=VARIANTS, default="paired")
    cli.add_argument("--receipt", type=Path, default=RECEIPT)
    cli.add_argument("--updates", type=int, default=16000)
    cli.add_argument("--batch", type=int, default=96)
    cli.add_argument("--pairs", type=int, default=16)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--small", type=int)
    cli.add_argument("--dest", type=Path, default=DEFAULT)
    cli.add_argument("--no-graph", action="store_false", dest="graph")
    opts = cli.parse_args()
    if opts.graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.default_stream())
        with torch.cuda.stream(stream):
            train(**vars(opts))
        stream.synchronize()
    else:
        train(**vars(opts))
