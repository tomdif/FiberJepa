"""Separate shape, score tiling and replay effects in a heterogeneous optimizer step.

Use the exact public thirteen-source update. Compare changing one factor at
a time, without saving a new model. Report the sensitivity of AdamW's first
step to sign changes and to the denominator floor. This is not a fit.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from fiber.multimodal import load_checkpoint
from fiber.multimodal.training import mixed as loss

from . import audit, chunked_check, train
from . import mixed_update as ref
from .download import digest
from .robot_data import ensure

OUTPUT = audit.PAPER / "mixed_precision"
EPS = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
EDGES = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
MODES = ("dense", "sliced", "tiled", "replay")
LR = 0.00015
WD = 0.01
PAIRS = (("dense", "sliced"), ("sliced", "tiled"), ("tiled", "replay"), ("dense", "replay"))


def objective(net, rows, mode, amp):
    device = net.encoder.prior.device.type
    if mode == "replay":
        return loss.backward_mixed(net, rows, bf16=amp, microbatch=ref.MICRO, tile=ref.TILE)
    if mode == "dense":
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            values = loss.mixed_loss(net, rows)
    else:
        ensure(mode in ("sliced", "tiled"), "Unknown experiment")
        groups = loss._groups(net, rows, replay=False)
        parts = []
        for sl in loss._tiles(len(rows), ref.MICRO):
            with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
                parts.append(loss._encode(net, rows[sl]))
        signals = loss._Values(*(torch.cat(xs) for xs in zip(*parts, strict=True)))
        values = loss._objective(signals, groups, 0.07, 1.0, ref.TILE if mode == "tiled" else None)
    values.loss.backward()
    return values


def trial(device, rows, mode, amp):
    net = load_checkpoint(
        audit.MODELS / (ref.NAME + ".pt"), sha256=ref.SHA, device=device
    ).model.train()
    params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD, eps=EPS[0])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    rec = objective(net, rows, mode, amp)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    used = [i for i, p in enumerate(params) if p.grad is not None]
    grad = torch.cat([params[i].grad.cpu().flatten() for i in used])
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    clipped = torch.cat([params[i].grad.cpu().flatten() for i in used])

    def flat():
        return torch.cat([params[i].detach().cpu().flatten() for i in used])

    initial = flat()
    opt.step()
    change = flat() - initial
    ideal = first(initial, clipped, EPS[0])
    discrepancy = chunked_check.diff(change, ideal)
    ensure(discrepancy["relative"] < 1e-4, "Optimizer formula mismatch")
    record = dict(
        loss=float(rec.loss.detach()),
        norm=float(norm),
        active=len(clipped),
        peak=peak,
        update_norm=float(change.norm()),
        approximation=discrepancy,
    )
    print("bf16" if amp else "fp32", mode, record, flush=True)
    return record, used, initial, (grad, clipped, change)


def first(initial, g, eps):
    """Exact-real AdamW first shift before float32 weight rounding."""
    return -LR * (WD * initial.double() + g.double() / (g.double().abs() + eps))


def compare(initial, a, b):
    grad, x, step = a
    alt, y, other = b
    g = chunked_check.diff(grad, alt)
    change = chunked_check.diff(step, other)
    delta = (step.double() - other.double()).square()
    sign = x * y < 0
    zero = (x == 0) ^ (y == 0)

    def bin_info(sel):
        return dict(
            coordinates=int(sel.sum()),
            flips=int((sel & sign).sum()),
            zero_crossings=int((sel & zero).sum()),
            squared_difference=float(delta[sel].sum()),
        )

    scale = x.abs()
    bins = []
    for low, high in zip((0.0, *EDGES), (*EDGES, math.inf), strict=True):
        bins.append(bin_info((scale >= low) & (scale < high)))
    sensitivity = []
    for eps in EPS:
        p = first(initial, x, eps)
        q = first(initial, y, eps)
        sensitivity.append(
            dict(
                eps=eps,
                shift=float(p.norm()),
                projection=float((-p * x.double()).sum()),
                **chunked_check.diff(p, q),
            )
        )
    return dict(
        gradient=g,
        step=change,
        bins=bins,
        sign=bin_info(sign),
        zero=bin_info(zero),
        sweep=sensitivity,
    )


def spec():
    return dict(
        parent=ref.specification(),
        eps=list(EPS),
        edges=list(EDGES),
        lr=LR,
        weight_decay=WD,
        methods=list(MODES),
        implementation=digest(Path(__file__)),
    )


def run(host, folder):
    device = torch.device("cuda")
    train.setup(device, ref.SEED)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    items, indices = ref.build()
    rows, inputs = ref.transfer(items, device)
    baseline = audit.record(ref.OUTPUT / (host + ".json"))
    ensure(
        baseline["batch"]["inputs"] == inputs and indices == baseline["batch"]["indices"],
        "Unmatched data",
    )
    data = {}
    for precision in ("fp32", "bf16"):
        measured = {}
        details = {}
        for which in MODES:
            result, idx, weights, v = trial(device, rows, which, precision == "bf16")
            if which == "dense":
                active, state = idx, weights
            ensure(idx == active and torch.equal(weights, state), "Different trainable weights")
            details[which] = v
            measured[which] = result
        effects = {}
        for a, b in PAIRS:
            delta = compare(state, details[a], details[b])
            effects[a + "_to_" + b] = delta
            print(
                precision,
                a,
                b,
                delta["gradient"]["relative"],
                delta["step"]["relative"],
                flush=True,
            )
        data[precision] = dict(measurements=measured, changes=effects)
        del details
    report = dict(
        protocol=spec(),
        inputs=inputs,
        source=digest(ref.OUTPUT / (host + ".json")),
        host=host,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
        results=data,
    )
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (host + ".json")).open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


def verify(d, baseline):
    ensure(set(d) == {"fp32", "bf16"}, "Required precisions")
    for prec, panel in d.items():
        methods = panel["measurements"]
        ensure(
            tuple(methods) == MODES and set(panel["changes"]) == {a + "_to_" + b for a, b in PAIRS},
            "Incomplete controls",
        )
        size = baseline[prec]["dense"]["active"]
        for k, o in methods.items():
            ensure(
                o["active"] == size and o["peak"] > 0 and o["approximation"]["relative"] < 1e-4,
                "Parameter or optimizer mismatch",
            )
            ensure(
                all(0 < o[f] < math.inf for f in ("loss", "norm", "update_norm")),
                "Nonfinite measurement",
            )
            if k in ("dense", "replay"):
                prior = baseline[prec]["dense" if k == "dense" else "cached"]
                ensure(abs(o["loss"] - prior["loss"]) < 0.001, "Different update")
        for v in panel["changes"].values():
            bins = v["bins"]
            ensure(
                len(bins) == len(EDGES) + 1 and sum(r["coordinates"] for r in bins) == size,
                "Incomplete bins",
            )
            for k, t in (("flips", "sign"), ("zero_crossings", "zero")):
                ensure(sum(r[k] for r in bins) == v[t]["coordinates"], "Sign counts")
            ensure([m["eps"] for m in v["sweep"]] == list(EPS), "Denominator sweep")
            for field in (v["gradient"], v["step"], *v["sweep"]):
                ensure(
                    -1.000001 <= field["cosine"] <= 1.000001 and 0 <= field["relative"] < math.inf,
                    "Invalid distance",
                )


def check(folder):
    for host in ("rtx", "a100"):
        original = ref.OUTPUT / (host + ".json")
        base = audit.record(original)
        d = audit.record(folder / (host + ".json"))
        ensure(
            d["host"] == host
            and d["device"] == base["device"]
            and d["source"] == digest(original)
            and d["inputs"] == base["batch"]["inputs"]
            and d["protocol"] == spec(),
            "Wrong run",
        )
        verify(d["results"], base["reports"])
        for prec, panel in d["results"].items():
            for pair, result in panel["changes"].items():
                print(
                    host,
                    prec,
                    pair,
                    *[round(result[k]["relative"] * 100, 7) for k in ("gradient", "step")],
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("rtx", "a100", "verify"))
    p.add_argument("--folder", type=Path, default=OUTPUT)
    args = p.parse_args()
    if args.action == "verify":
        check(args.folder)
    else:
        run(args.action, args.folder)
