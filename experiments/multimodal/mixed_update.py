"""One heterogeneous training update with an independent target path across thirteen sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, load_checkpoint
from fiber.multimodal.signals import NUMERIC, STREAMS
from fiber.multimodal.training import mixed as loss

from . import (
    audit,
    bridge,
    bridge_data,
    chunked_check,
    gallery_memory,
    spoken,
    spoken_data,
    streams,
    train,
)
from .download import digest
from .robot_data import ensure

OUTPUT = audit.PAPER / "mixed_update"
SEED = 728341
COUNT = 6
MICRO = 7
TILE = 11
SOURCES = (*streams.ALL, "spoken", "bridge")
NAME = gallery_memory.NAME
SHA = gallery_memory.SHA


def label(signal):
    # A caption requested via different histories is one positive group.
    values = signal.values
    return hashlib.sha256(values[values != 0].long().numpy().tobytes()).hexdigest()


def ordinary(ds, idx):
    window = ds.window(torch.tensor([int(idx)]))
    targets = []
    for k, x in window.future.items():
        if k in NUMERIC:
            for i, h in enumerate(streams.HORIZONS):
                targets.append(loss.Target(k, h, Signal.now(x[:, i])))
        else:
            targets.append(loss.Target(k, 8, Signal.now(x)))
    if window.label is not None:
        words = Signal.now(ds.tokens[window.label])
        targets.append(loss.Target("text", 0, words, label(words)))
    return loss.Example(window.history, targets, window.plan)


def described(gallery, idx):
    d = {k: gallery.signal(k, np.array([idx]), "cpu") for k in spoken.MODALITIES}
    target = loss.Target("text", 0, d["text"], label(d["text"]))
    return [loss.Example({k: d[k]}, [target]) for k in ("rgb", "audio")] + [
        loss.Example({"text": d["text"], "audio": d["audio"]}, [loss.Target("rgb", 0, d["rgb"])]),
        loss.Example({"text": d["text"], "rgb": d["rgb"]}, [loss.Target("audio", 0, d["audio"])]),
    ]


def demonstration(clips, idx):
    x = clips.observe(np.array([idx]), "cpu")
    text = clips.sentence(clips.clips["label"][[idx]], "cpu")
    future = [
        loss.Target(k, bridge.HORIZON, Signal.now(x[k].values[:, -1])) for k in ("state", "rgb")
    ]
    return loss.Example(bridge.prefix(x), [*future, loss.Target("text", 0, text, label(text))])


def build():
    rng = np.random.default_rng(SEED)
    result = []
    indices = {}
    for name in streams.ALL:
        ds = streams.load(name, "train")
        ids = rng.choice(ds.rows.numpy(), COUNT, replace=False)
        result.extend(ordinary(ds, i) for i in ids)
        indices[name] = dict(hash=ds.sha256, rows=ids.tolist())
        del ds
        print("read", name, flush=True)
    gallery = spoken.load("train")
    ids = spoken.distinct(gallery.owner, gallery.phrase, COUNT, rng)
    for i in ids:
        result.extend(described(gallery, i))
    indices["spoken"] = dict(hash=digest(spoken_data.INDEX), rows=ids.tolist())
    clips = bridge.load("train")
    ids = rng.choice(len(clips.clips["episode"]), COUNT, replace=False)
    result.extend(demonstration(clips, i) for i in ids)
    indices["bridge"] = dict(hash=digest(bridge_data.INDEX), rows=ids.tolist())
    rng.shuffle(result)
    return result, indices


def transfer(items, device):
    fingerprint = hashlib.sha256()

    def stage(t):
        if t is None:
            fingerprint.update(b"None")
            return None
        fingerprint.update(str((t.shape, t.dtype)).encode())
        fingerprint.update(t.contiguous().numpy().tobytes())
        return t.to(device)

    def signal(s):
        return Signal(*(stage(v) for v in (s.values, s.present, s.times, s.channels)))

    rows = []
    for item in items:
        d = {}
        for k, s in item.history.items():
            fingerprint.update(k.encode())
            d[k] = signal(s)
        targets = []
        for t in item.targets:
            fingerprint.update(str((t.sensor, t.horizon, t.identity)).encode())
            targets.append(loss.Target(t.sensor, t.horizon, signal(t.signal), t.identity))
        rows.append(loss.Example(d, targets, stage(item.plan)))
    return rows, fingerprint.hexdigest()


def trial(device, rows, cached, low_precision):
    model = load_checkpoint(audit.MODELS / (NAME + ".pt"), device=device, sha256=SHA).model.train()
    params = list(model.parameters())
    initial = [p.detach().cpu() for p in params]
    opt = torch.optim.AdamW(params, lr=0.00015, weight_decay=0.01)
    counts = dict(encoder=0, decoder=0)

    def hook(k):
        def count(*_):
            counts[k] += 1

        return count

    handles = [
        model.encoder.register_forward_hook(hook("encoder")),
        model.decode[0].register_forward_hook(hook("decoder")),
    ]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    try:
        if cached:
            values = loss.backward_mixed(
                model, rows, microbatch=MICRO, tile=TILE, bf16=low_precision
            )
        else:
            with torch.autocast("cuda", enabled=low_precision, dtype=torch.bfloat16):
                values = loss.mixed_loss(model, rows)
            values.loss.backward()
    finally:
        for handle in handles:
            handle.remove()
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() - base
    used = [j for j, p in enumerate(params) if p.grad is not None]
    grad = torch.cat([params[j].grad.cpu().flatten() for j in used])
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    opt.step()
    update = torch.cat(
        [(p.detach().cpu() - b).flatten() for p, b in zip(params, initial, strict=True)]
    )
    info = dict(
        calls=counts,
        seconds=duration,
        peak=peak,
        base=base,
        active=len(grad),
        gradient_norm=float(norm),
        update_norm=float(update.norm()),
        **{k: float(v.detach()) for k, v in values._asdict().items()},
    )
    return info, used, grad, update


def specification():
    return dict(
        model=NAME,
        sha256=SHA,
        count=COUNT,
        seed=SEED,
        microbatch=MICRO,
        tile=TILE,
        sources=list(SOURCES),
        inputs=digest(bridge_data.INDEX),
        captions=digest(spoken_data.INDEX),
        code={
            f.name: digest(f)
            for f in (
                Path(__file__),
                Path(loss.__file__),
                Path(streams.__file__),
                Path(spoken.__file__),
                Path(bridge.__file__),
            )
        },
        backbone=train.source_hashes(),
    )


def run(host, folder):
    device = torch.device("cuda")
    train.setup(device, SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    raw, indices = build()
    rows, checksum = transfer(raw, device)
    galleries = {}
    for item in raw:
        for t in item.targets:
            k = t.sensor + "_" + str(t.horizon)
            rec = galleries.setdefault(k, [])
            rec.append(t.identity if t.identity is not None else len(rec))
    info = dict(
        examples=len(rows),
        queries=sum(map(len, galleries.values())),
        indices=indices,
        inputs=checksum,
        sensors=sorted({k for r in rows for k in r.history}),
        groups={k: dict(size=len(v), ids=len(set(v))) for k, v in galleries.items()},
    )
    reports = {}
    for dtype in ("fp32", "bf16"):
        dense, ids, grad, update = trial(device, rows, False, dtype == "bf16")
        cached, active, other, change = trial(device, rows, True, dtype == "bf16")
        ensure(ids == active, "Different active parameters")
        comparison = dict(
            dense=dense,
            cached=cached,
            gradient=chunked_check.diff(grad, other),
            update=chunked_check.diff(update, change),
        )
        reports[dtype] = comparison
        print(dtype, comparison, flush=True)
    data = dict(
        host=host,
        spec=specification(),
        batch=info,
        reports=reports,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
    )
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (host + ".json")).open("x") as f:
        f.write(json.dumps(data, indent=2, allow_nan=False) + "\n")


def verify(batch, reports):
    ensure(
        set(batch["indices"]) == set(SOURCES) and batch["sensors"] == sorted(STREAMS),
        "Wrong input coverage",
    )
    ensure(batch["examples"] == COUNT * (len(SOURCES) + 3), "Wrong row count")
    for k, record in batch["indices"].items():
        sha = (
            digest(spoken_data.INDEX)
            if k == "spoken"
            else digest(bridge_data.INDEX)
            if k == "bridge"
            else audit.pack_hash(k, "train")
        )
        ensure(
            sha == record["hash"] and len(set(record["rows"])) == len(record["rows"]) == COUNT,
            "Wrong training data",
        )
    ensure(
        batch["queries"] == sum(d["size"] for d in batch["groups"].values()),
        "Different request count",
    )
    t = batch["groups"]["text_0"]
    ensure(t["size"] - t["ids"] >= COUNT, "Missing repeated positives")
    ensure(set(reports) == {"fp32", "bf16"}, "Missing precision")
    for dtype, v in reports.items():
        for tag in ("dense", "cached"):
            q = v[tag]
            calls = 2 * math.ceil(batch["examples"] / MICRO) if tag == "cached" else 1
            ensure(
                q["calls"] == dict(encoder=calls * 2, decoder=calls), "Wrong number of shared calls"
            )
            ensure(
                all(math.isfinite(s) and s > 0 for k, s in q.items() if k != "calls"),
                "Invalid update",
            )
            ensure(abs(q["loss"] - q["latent"] - q["numeric"]) < 1e-5, "Loss mismatch")
        ensure(v["dense"]["active"] == v["cached"]["active"], "Active gradients")
        for kind in ("gradient", "update"):
            item = v[kind]
            ensure(
                0 <= item["relative"] < math.inf
                and 0 <= item["maximum"] < math.inf
                and -1.000001 <= item["cosine"] <= 1.000001,
                "Gradient diagnostics",
            )
        if dtype == "fp32":
            ensure(v["gradient"]["relative"] < 1e-3, "Different FP32 result")


def check(folder):
    baseline = None
    for host, hardware in (("a100", "A100"), ("rtx", "RTX PRO 6000")):
        d = audit.record(folder / (host + ".json"))
        ensure(
            d["host"] == host and hardware in d["device"] and d["spec"] == specification(),
            "Parameters changed",
        )
        if baseline is None:
            baseline = d["batch"]
        ensure(d["batch"] == baseline, "Inputs changed between devices")
        verify(d["batch"], d["reports"])
        print(host, d["batch"]["examples"], d["batch"]["queries"], d["reports"]["fp32"]["gradient"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("a100", "rtx", "verify"))
    p.add_argument("--folder", type=Path, default=OUTPUT)
    args = p.parse_args()
    if args.action == "verify":
        check(args.folder)
    else:
        run(args.action, args.folder)
