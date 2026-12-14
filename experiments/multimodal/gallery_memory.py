"""Real-data memory and derivative checks for one aligned multimodal objective."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from fiber.multimodal import Signal, load_checkpoint
from fiber.multimodal.training import paired

from . import audit, chunked_check, spoken, spoken_data, spoken_objective, train
from .download import digest
from .robot_data import ensure

OUTPUT = audit.PAPER / "gallery_memory"
NAME = "shared12_s0"
SHA = "bbc8b5d0767c3c0a2332c1e308867d9d2943f4d4969cb29eb511178357ff46be"
BATCH = 256
MICRO = 32
TILE = 256
SEED = 550217
SIZES = (256, 1024, 4096)
OMIT = "text"


def move(signals, device):
    moved = {}
    tensors = []
    for key, s in signals.items():
        fields = [s.values, s.present, s.times, s.channels]
        moved[key] = Signal(*(v.to(device) if v is not None else None for v in fields))
        tensors.extend(t for t in fields if t is not None)
    return moved, dict(
        input_bytes=sum(t.numel() * t.element_size() for t in tensors),
        inputs=hashlib.sha256(
            b"".join(t.contiguous().numpy().tobytes() for t in tensors)
        ).hexdigest(),
    )


def record(net, signals, method, bf16):
    if method == "cached":
        return paired.backward_paired(
            net, signals, omit=OMIT, microbatch=MICRO, tile=TILE, bf16=bf16
        )
    totals = {}
    n = len(signals["rgb"].values)
    for sl in paired._slices(0, n, MICRO if method == "separate" else n):
        part = {k: paired._sample(v, sl) for k, v in signals.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
            loss, stats = spoken_objective.batch(net, part, omit=OMIT)
        weight = (sl.stop - sl.start) / n
        (loss * weight).backward()
        for k, v in stats.items():
            totals[k] = totals.get(k, 0) + v.detach() * weight
    return totals


def trial(device, signals, method, bf16):
    net = load_checkpoint(audit.MODELS / (NAME + ".pt"), device=device, sha256=SHA).model.train()
    params = list(net.parameters())
    ensure(all(p.grad is None for p in params), "Stale gradient")
    before = [p.detach().cpu() for p in params]
    opt = torch.optim.AdamW(params, lr=0.00015, weight_decay=0.01)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    values = record(net, signals, method, bf16)
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    extra = torch.cuda.max_memory_allocated() - base
    used = [i for i, p in enumerate(params) if p.grad is not None]
    gradients = torch.cat([params[i].grad.cpu().flatten() for i in used])
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    opt.step()
    update = torch.cat(
        [(p.detach().cpu() - b).flatten() for p, b in zip(params, before, strict=True)]
    )
    stats = dict(
        metrics={k: float(t) for k, t in values.items()},
        active=len(gradients),
        peak=extra,
        base=base,
        sec=duration,
        norm=float(norm),
        update=float(update.norm()),
    )
    return stats, used, gradients, update


def specification():
    return dict(
        model=NAME,
        sha256=SHA,
        batch=BATCH,
        microbatch=MICRO,
        tile=TILE,
        seed=SEED,
        omit=OMIT,
        index=digest(spoken_data.INDEX),
        implementation=digest(Path(paired.__file__)),
        dense=digest(Path(spoken_objective.__file__)),
        sampler=digest(Path(spoken.__file__)),
        program=digest(Path(__file__)),
    )


def run(host, output):
    device = torch.device("cuda")
    train.setup(device, SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset = spoken.load("train")
    results = {}
    for n in SIZES:
        signals, info = move(dataset.sample(n, SEED, "cpu"), device)
        for bf16 in (False, True) if n == BATCH else (True,):
            row = dict(**info, count=n, bf16=bf16)
            if n == BATCH:
                dense, used, grad, update = trial(device, signals, "dense", bf16)
                row["dense"] = dense
                for method in ("cached", "separate"):
                    obj, indices, other, applied = trial(device, signals, method, bf16)
                    ensure(indices == used, "Changed set of active parameters")
                    obj.update(
                        gradient_diff=chunked_check.diff(grad, other),
                        update_diff=chunked_check.diff(update, applied),
                    )
                    row[method] = obj
            else:
                row["cached"] = trial(device, signals, "cached", bf16)[0]
            tag = str(n) + ("_bf16" if bf16 else "_fp32")
            results[tag] = row
            m = row["cached"]
            print(
                tag,
                {
                    k: (round(row[k]["peak"] / 2**20, 1), round(row[k]["sec"], 3))
                    for k in ("dense", "cached", "separate")
                    if k in row
                },
                m.get("gradient_diff", ""),
                m.get("update_diff", ""),
                flush=True,
            )
        del signals
    obj = dict(
        spec=specification(),
        host=host,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(device),
        results=results,
    )
    output.mkdir(parents=True, exist_ok=True)
    path = output / (host + ".json")
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def check(folder):
    common = {}
    for host, hardware in (("a100", "A100"), ("rtx", "RTX PRO 6000")):
        row = audit.record(folder / (host + ".json"))
        ensure(
            row["host"] == host and row["spec"] == specification() and hardware in row["device"],
            "Wrong conditions",
        )
        ensure(
            set(row["results"]) == {"256_fp32", "256_bf16", "1024_bf16", "4096_bf16"},
            "Missing conditions",
        )
        for tag, item in row["results"].items():
            n = int(tag.split("_")[0])
            ensure(n == item["count"] and item["bf16"] == tag.endswith("bf16"), "Precision")
            invariant = [item["inputs"], item["input_bytes"]]
            ensure(common.setdefault(n, invariant) == invariant, "Unmatched training examples")
            for method in ("dense", "cached", "separate") if n == BATCH else ("cached",):
                outcome = item[method]
                ensure(
                    all(
                        outcome[k] > 0 for k in ("peak", "base", "active", "norm", "sec", "update")
                    ),
                    "Invalid measurements",
                )
                ensure(
                    outcome["metrics"]["loss"] > 0 and len(outcome["metrics"]) == 8,
                    "Missing objective",
                )
            if n == BATCH:
                ensure(
                    item["cached"]["active"]
                    == item["dense"]["active"]
                    == item["separate"]["active"],
                    "Active count",
                )
                if not item["bf16"]:
                    ensure(
                        item["cached"]["gradient_diff"]["relative"] < 1e-3,
                        "Inconsistent FP32 gradient",
                    )
            print(host, tag, item["cached"]["peak"], item["cached"]["metrics"]["loss"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=("a100", "rtx"))
    parser.add_argument("--out", type=Path, default=OUTPUT)
    a = parser.parse_args()
    if a.host is not None:
        run(a.host, a.out)
    else:
        check(a.out)
