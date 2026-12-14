"""Compare one heterogeneous forward pass with separate calls on real development windows.

No feature caches, trainer state, routing, post-hoc corrections or raw
measurements are in the resulting file. Each call takes one row from every
available data source plus a separate text-only request.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Query, Signal, encode_text, load_checkpoint, predict_batch
from fiber.multimodal.signals import STREAMS

from . import evaluate, streams
from .robot_data import ensure

TOLERANCE = 1e-4


def request(w):
    outputs = []
    if w.label is not None:
        outputs.append(("text", 0))
    if "state" in w.future:
        outputs.extend(("state", h) for h in (1, 4, 8))
    for k in ("rgb", "wrist", "touch", "audio"):
        if k in w.future:
            outputs.append((k, 8))
    return Query(w.history, outputs, w.plan)


def rows(pack, root, count):
    inputs = [{} for _ in range(count)]
    sources = {}
    for name, cal in pack.calibration.items():
        ds = streams.load(name, "dev", root=root, device="cpu", stats=cal.stats)
        selected = evaluate.choose(ds)
        ensure(len(selected) >= count, "Too many examples")
        indices = selected[np.linspace(0, len(selected) - 1, count, dtype=int)]
        for d, j in zip(inputs, indices, strict=True):
            d[name] = request(ds.window(torch.tensor([int(j)])))
        sources[name] = dict(sha256=ds.sha256, rows=indices.tolist())
        del ds
    # These are independent text queries. Do not attach a label to an observation.
    phrases = ["right", "down", "left", "up", "walking", "clapping", "go", "stop"]
    for i, d in enumerate(inputs):
        tokens = encode_text([phrases[i % len(phrases)]])
        d["text_only"] = Query({"text": Signal.now(tokens)}, [("audio", 0), ("state", 0)])
    return inputs, sources


def stage(q, device):
    def move(t):
        return t.to(device) if t is not None else None

    def signal(s):
        return Signal(move(s.values), move(s.present), move(s.times), move(s.channels))

    return Query(
        {k: signal(s) for k, s in q.history.items()},
        q.requests,
        move(q.plan),
        move(q.channels),
        move(q.cue),
    )


@torch.inference_mode()
def parity(model, sets):
    device = model.encoder.prior.device
    result = {}
    sums = dict(rows=0, requests=0, encoder_calls=0, batches=0)
    for i, group in enumerate(sets):
        names = list(group)
        np.random.default_rng(53272 + i).shuffle(names)
        batch = [stage(group[k], device) for k in names]
        calls = []
        handle = model.encoder.register_forward_hook(lambda *args: calls.append(True))
        try:
            predictions = predict_batch(model, batch)
        finally:
            handle.remove()
        ensure(calls == [True], "Expected one common scene read")
        sums["batches"] += 1
        sums["encoder_calls"] += len(calls)
        for name, pred, item in zip(names, predictions, batch, strict=True):
            out = result.setdefault(
                name,
                dict(
                    sensors=[k for k in STREAMS if k in item.history],
                    commands=item.plan is not None,
                    queries=[list(q) for q in item.requests],
                    latent_max_abs=[],
                    numeric_max_abs=[],
                ),
            )
            single = model(
                item.history, item.requests, item.plan, channels=item.channels, cue=item.cue
            )
            for field, a, b in zip(
                ("latent_max_abs", "numeric_max_abs"), pred, single, strict=True
            ):
                ensure(a.shape == b.shape, "Forecast shape")
                err = float((a.float() - b.float()).abs().max())
                ensure(
                    np.isfinite(err) and err <= TOLERANCE, f"Different output {name} {field}: {err}"
                )
                out[field].append(err)
            sums["rows"] += 1
            sums["requests"] += len(item.requests)
    return result, sums


def run(a):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    pack = load_checkpoint(a.model, device=a.device)
    records, src = rows(pack, a.root, a.batches)
    outcomes, totals = parity(pack.model, records)
    maximum = max(
        max(item[key])
        for item in outcomes.values()
        for key in ("latent_max_abs", "numeric_max_abs")
    )
    hardware = torch.cuda.get_device_name(a.device) if a.device.type == "cuda" else a.device.type
    summary = dict(
        model=pack.info["sha256"],
        count=pack.info["count"],
        split="dev",
        precision="float32",
        torch=str(torch.__version__),
        device=hardware,
        inputs=src,
        outputs=outcomes,
        totals=totals,
        tolerance=TOLERANCE,
        max_absolute_difference=maximum,
    )
    path = a.output / a.model.stem / (a.device.type + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(a.model.stem, totals, hardware, "maximum error", maximum, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--device", type=torch.device, default="cpu")
    p.add_argument("--output", type=Path, default=Path("benchmarks/multimodal/mixed"))
    p.add_argument("--batches", type=int, default=32)
    run(p.parse_args())
