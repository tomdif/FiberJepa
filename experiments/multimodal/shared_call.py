"""A single prediction call for every sensor subset and every development source.

This checks equivalence, masking and time order. None of these checks
measure the correctness of a forecast against the outside world.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Query, Signal, load_checkpoint, predict_batch
from fiber.multimodal.signals import NUMERIC, STREAMS

from . import audit, bridge, bridge_data, mixed, object_probe, spoken, spoken_data, streams, train
from .download import digest
from .robot_data import ensure

SEED = 211077
ALL = (1 << len(STREAMS)) - 1
ASK = (
    ("text", 0),
    ("audio", 0),
    ("state", 1),
    ("state", 4),
    ("touch", 4),
    ("state", 8),
    ("rgb", 8),
    ("wrist", 8),
    ("touch", 8),
    ("action", 4),
    ("state", 4),
)
TOL = mixed.TOLERANCE


def logged(model, rows):
    """Require one read and one visit to the first block of the shared decoder."""
    counts = {"encoder": 0, "decoder": 0}

    def hook(name):
        def count(*_):
            counts[name] += 1

        return count

    observers = [
        model.encoder.register_forward_hook(hook("encoder")),
        model.decode[0].register_forward_hook(hook("decoder")),
    ]
    try:
        out = predict_batch(model, rows)
    finally:
        for handle in observers:
            handle.remove()
    ensure(counts == {"encoder": 1, "decoder": 1}, "Unexpected dispatch")
    return out, counts


def measured(model, rows):
    out, calls = logged(model, rows)
    ensure(len(out) == len(rows), "Partial batch")
    for q, r in zip(rows, out, strict=True):
        ensure(
            r.latent.shape == (1, len(q.requests), model.config.latent)
            and r.values.shape == (1, len(q.requests), 16),
            "Forecast dimensions",
        )
        ensure(
            torch.isfinite(r.values).all() and ((r.latent.norm(dim=-1) - 1).abs() <= 1e-5).all(),
            "Nonfinite or collapsed embedding",
        )
    return out, calls


def check(x, y, items=None):
    result = {}
    for name, a, b in zip(("latent", "values"), x, y, strict=True):
        ensure(a.shape == b.shape, "Shape")
        err = (a - b).abs()
        result[name] = float((err if items is None else err[:, items]).max())
        ensure(result[name] <= TOL, f"{name} differs by {result[name]}")
    return result


def stream_query(model, row):
    parts = []
    for name, sig in row.history.items():
        for start in range(sig.values.size(1)):
            sl = slice(start, start + 1)
            parts.append(
                {
                    name: Signal(
                        sig.values[:, sl],
                        sig.present[:, sl],
                        sig.times[sl],
                        None if sig.channels is None else sig.channels[:, sl],
                    )
                }
            )
    return model.predict(
        model.observe_stream(parts), row.requests, row.plan, channels=row.channels, cue=row.cue
    )


def fixtures(model):
    g = torch.Generator().manual_seed(SEED)
    dims = {
        "rgb": (64, 64, 3),
        "wrist": (64, 64, 3),
        "audio": (64, 64),
        "text": (96,),
        "state": (7,),
        "action": (5,),
        "touch": (4,),
    }
    rows = []
    dense = []
    for bits in range(1, ALL + 1):
        keep = {}
        masked = {}
        for j, name in enumerate(STREAMS):
            present = bool(bits & (1 << j))
            n = 1 + ((bits * 13 + j * 7) % 4)
            shape = (1, n, *dims[name])
            valid = torch.ones((1, n), dtype=torch.bool)
            if n > 2:
                valid[:, 0] = False
            times = torch.tensor([-6.0, -3.0, -1.0, 0.0])[-n:]
            if name == "action":
                times = times - 1
            channels = None
            if name in NUMERIC:
                values = torch.randn(shape, generator=g)
                channels = torch.rand(shape, generator=g) > 0.2
                channels[:, :, 0] = True
                values[~channels] = float("nan")
            elif name == "text":
                values = torch.randint(1, 257, shape, generator=g)
            else:
                if name == "audio" and bits % 2:
                    shape = (*shape, 2)
                values = torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)
            signal = Signal(values, valid, times, channels)
            if present:
                keep[name] = signal
                masked[name] = signal
            else:
                # Values hidden by a false mask must not influence any output.
                blank = (
                    values.fill_(float("nan"))
                    if name in NUMERIC
                    else values.fill_(999 if name == "text" else 255)
                )
                masked[name] = Signal(blank, torch.zeros_like(valid), times, channels)
        plan = torch.randn(1, 8, 5, generator=g)
        channels = torch.tensor([[True, True, False, True, True]])
        plan[:, :, 2] = float("nan")
        cue = torch.nn.functional.normalize(torch.randn(1, model.config.latent, generator=g))
        if bits % 3 == 0:
            plan = channels = None
        if bits % 4 < 2:
            cue = None
        row = Query(keep, ASK, plan, channels, cue)
        rows.append(row)
        dense.append(replace(row, history=masked))
    return rows, dense


@torch.inference_mode()
def subsets(model):
    rows, dense = fixtures(model)
    device = next(model.parameters()).device
    rows = [mixed.stage(x, device) for x in rows]
    dense = [mixed.stage(x, device) for x in dense]
    actual, calls = measured(model, rows)
    extended, _ = measured(model, dense)
    backwards, _ = measured(model, list(reversed(rows)))
    changed = []
    for q in rows:
        u = None if q.plan is None else q.plan.clone()
        if u is not None:
            u[:, 4:] = -u[:, 4:] + 2
        changed.append(replace(q, plan=u))
    suffix, _ = measured(model, changed)
    no_goal, _ = measured(model, [replace(q, cue=None, plan=None, channels=None) for q in rows])
    end = [i for i, (_, h) in enumerate(ASK) if h <= 4]
    now = [i for i, (_, h) in enumerate(ASK) if h == 0]
    values = []
    for i, (q, obs) in enumerate(zip(rows, actual, strict=True)):
        single = model(q.history, ASK, q.plan, channels=q.channels, cue=q.cue)
        values.append(
            dict(
                mask=i + 1,
                alone=check(obs, single),
                reverse=check(obs, backwards[-1 - i]),
                absent=check(obs, extended[i]),
                stream=check(single, stream_query(model, q)),
                suffix=check(obs, suffix[i], end),
                now=check(obs, no_goal[i], now),
            )
        )
    keys = ["alone", "reverse", "absent", "stream", "suffix", "now"]
    extreme = {k: max(max(row[k].values()) for row in values) for k in keys}
    return dict(
        seed=SEED,
        streams=list(STREAMS),
        requests=list(ASK),
        batch_size=ALL,
        calls=calls,
        queries=ALL * len(ASK),
        worst=extreme,
        rows=values,
    )


def groups(bundle, count, root):
    """Same first 11 sources as mixed.py. Add human captions and robot motion."""
    dev = {k: c for k, c in bundle.calibration.items() if k in streams.ALL}
    ensure(set(dev) == set(streams.ALL), "Need all eleven sources")
    rows, info = mixed.rows(replace(bundle, calibration=dev), root, count)
    for d in rows:
        del d["text_only"]
    is_joint = "bridge" in bundle.calibration
    is_spoken = "continuation" in bundle.info
    if is_spoken:
        gallery = spoken.load("dev")
        ids = np.linspace(0, len(gallery.owner) - 1, count, dtype=int)
        for j, (i, d) in enumerate(zip(ids, rows, strict=True)):
            target = spoken.MODALITIES[j % 3]
            d["spoken"] = Query(
                {
                    k: gallery.signal(k, np.array([i]), "cpu")
                    for k in spoken.MODALITIES
                    if k != target
                },
                [(target, 0)],
            )
        info["spoken"] = dict(sha256=digest(spoken_data.INDEX), rows=ids.tolist())
    if is_joint:
        clips = bridge.load("dev")
        ensure(clips.calibration == bundle.calibration["bridge"], "Wrong state calibration")
        ids = np.linspace(0, len(clips.clips["episode"]) - 1, count, dtype=int)
        for j, (i, d) in enumerate(zip(ids, rows, strict=True)):
            data = clips.observe(np.array([i]), "cpu")
            data = bridge.prefix(data)
            d["bridge"] = Query(data, [("state", 8), ("rgb", 8), ("audio", 0), ("text", 0)])
        info["bridge"] = dict(sha256=digest(bridge_data.INDEX), rows=ids.tolist())
    return rows, info


@torch.inference_mode()
def sources(bundle, count, root):
    device = next(bundle.model.parameters()).device
    rows, inputs = groups(bundle, count, root)
    outcomes = []
    for i, group in enumerate(rows):
        names = list(group)
        np.random.default_rng(SEED + i).shuffle(names)
        batch = [mixed.stage(group[k], device) for k in names]
        together, calls = measured(bundle.model, batch)
        diffs = {}
        for key, item, got in zip(names, batch, together, strict=True):
            expected = bundle.model(
                item.history, item.requests, item.plan, channels=item.channels, cue=item.cue
            )
            diffs[key] = dict(
                sensors=list(item.history), requests=item.requests, **check(got, expected)
            )
        outcomes.append(dict(calls=calls, checks=diffs))
    return dict(
        inputs=inputs,
        batches=count,
        rows=sum(len(r) for r in rows),
        queries=sum(len(q.requests) for r in rows for q in r.values()),
        worst=max(
            m
            for row in outcomes
            for d in row["checks"].values()
            for m in (d["latent"], d["values"])
        ),
        results=outcomes,
    )


def run(a):
    device = torch.device(a.device)
    train.setup(device, SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    name = a.model.stem
    pack = load_checkpoint(a.model, device=device, sha256=object_probe.identity(name, "dev"))
    dest = a.output / name / (device.type + ".json")
    record = dict(
        model=pack.info["sha256"],
        count=pack.info["count"],
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        script=digest(Path(__file__)),
        tolerance=TOL,
        subsets=subsets(pack.model),
    )
    print(name, "subsets", record["subsets"]["worst"], flush=True)
    if a.batches:
        ensure(a.batches > 0, "Batch count")
        real = sources(pack, a.batches, a.root)
        print(
            "sources",
            len(real["inputs"]),
            "queries",
            real["queries"],
            "maximum",
            real["worst"],
            flush=True,
        )
        record["real"] = real
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("x") as f:
        f.write(json.dumps(record, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=audit.PAPER / "shared_call")
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--batches", type=int, default=0)
    run(p.parse_args())
