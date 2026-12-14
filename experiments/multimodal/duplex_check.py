"""Verify training and recovery on two different accelerators using matching tensor digests."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint

from . import audit, deterministic, distributed, duplex, streams, tables
from .download import digest
from .robot_data import ensure

ROOT = audit.ROOT / "duplex"
OUT = audit.PAPER / "duplex.json"
PAIR = "dualgpu"
RESTART = "dualsegments"
LEFT = "serial_ampere"
RIGHT = "serial_blackwell"
REPEAT = "dualrepeat"
EXACT = "dualstrict"
SPLIT = "dualstrictsplit"
JOINT = (PAIR, RESTART, REPEAT, EXACT, SPLIT)
RUNS = (*JOINT, LEFT, RIGHT)
COUNT = 104
MID = 52


def inspect(name, final):
    """Compare receipts written independently on both hosts after successful exchanges."""
    files = {}
    hashes = []
    traffic = 0
    packets = 0
    for start, end in [(0, MID), (MID, COUNT)] if name in (RESTART, SPLIT) else [(0, COUNT)]:
        common = None
        for rank in range(2):
            part = ROOT / name / f"rank{rank}_{end}.json"
            files[part.as_posix()] = digest(part)
            payload = audit.record(part)
            trace = payload["records"]
            ensure(
                payload["rank"] == rank and (common is None or trace == common),
                "Worker receipts differ",
            )
            ensure(
                [r["step"] for r in trace] == list(range(start, end + 1)), "Verification schedule"
            )
            for earlier, later in zip(trace, trace[1:], strict=False):
                ensure(
                    earlier["bytes_sent"] < later["bytes_sent"]
                    and earlier["packets"] < later["packets"],
                    "Missing traffic",
                )
            common = trace
        if hashes:
            ensure(hashes.pop() == common[0]["weights"], "Resume boundary")
        hashes.extend(r["weights"] for r in common)
        traffic += common[-1]["bytes_sent"]
        packets += common[-1]["packets"]
    ensure(
        len(hashes) == len(set(hashes)) == COUNT + 1 and hashes[-1] == final, "Wrong final weights"
    )
    return dict(
        files=files,
        bytes_each_way=traffic,
        packets_each_way=packets,
        framed_bytes_each_way=traffic + packets * duplex.HEADER.size,
    ), hashes


def comparison(models, logs, target, baseline=PAIR):
    a = models[baseline].state_dict()
    b = models[target].state_dict()
    ensure(a.keys() == b.keys(), "Different model")
    first = torch.cat([v.flatten().double() for v in a.values()])
    other = torch.cat([v.flatten().double() for v in b.values()])
    delta = (first - other).abs()
    trace = {}
    for k in ("loss_0", "loss_1", "loss", "gradient", "relative_update"):

        def col(n):
            return np.asarray([r[k] for r in logs[n]["trace"] if k in r])

        diff = np.abs(col(target) - col(baseline))
        trace[k] = dict(
            mean=float(diff.mean()), max=float(diff.max()), same=int((diff == 0).sum()), n=len(diff)
        )
    return dict(
        same=int((delta == 0).sum()),
        stored=delta.numel(),
        maximum=float(delta.max()),
        rms=float(delta.norm() / math.sqrt(delta.numel())),
        relative=float(delta.norm() / first.norm()),
        trace=trace,
    )


def check():
    audit.start()
    summaries = {}
    models = {}
    files = {}
    records = {}
    logs = {}
    signature = None
    for name in RUNS:
        stat = audit.trace(name)
        logs[name] = audit.record(audit.ROOT / "train" / (name + ".json"))
        pack = load_checkpoint(audit.MODELS / (name + ".pt"), sha256=stat["sha256"])
        models[name] = pack.model
        config = logs[name]["training"]
        trace = logs[name]["trace"]
        joint = name in JOINT
        ensure(
            set(config["training"]) == {*streams.ALL, "explore"}
            and config["steps"] == COUNT
            and config["precision"] == "bf16"
            and config["bs"] == 64
            and config["probe"] == 4
            and config["seed"] == 0
            and config["lr"] == 0.0004
            and config["clip"] == 1
            and config["distributed"]["batches_per_step"] == 2
            and config["mapped"]
            and config["size"] == "micro"
            and config["reciprocal"]
            and config["config"]["paths"] == "area"
            and config["config"]["temporal"]
            and all(r["workers"] == 1 + int(joint) for r in trace),
            "Changed study",
        )
        manifest = {k: v for k, v in config.items() if k not in ("device", "workers", "sources")}
        sources = dict(config["sources"])
        if joint:
            ensure(
                sources.pop("experiments/multimodal/duplex.py") == digest(Path(duplex.__file__)),
                "Changed transport",
            )
        if name in (EXACT, SPLIT):
            ensure(
                manifest.pop("deterministic")
                == dict(algorithms=True, cudnn=True, math_attention=True, cublas=":4096:8")
                and sources.pop("experiments/multimodal/deterministic.py")
                == digest(Path(deterministic.__file__)),
                "Determinism recipe",
            )
        manifest["sources"] = sources
        ensure(signature is None or signature == manifest, "Workers used different recipes")
        signature = manifest
        key = distributed.fingerprint(pack.model)
        for p in (audit.MODELS / (name + ".pt"), audit.ROOT / "train" / (name + ".json")):
            files[p.as_posix()] = digest(p)
        summaries[name] = dict(
            hardware=stat["hardware"],
            clipped=stat["clipped"],
            peak=stat["norm_max"],
            sha256=stat["sha256"],
            tensors=key,
            first=float(np.mean([r["loss"] for r in trace[:13]])),
            last=float(np.mean([r["loss"] for r in trace[-13:]])),
        )
        if joint:
            transfers, records[name] = inspect(name, key)
            files.update(transfers.pop("files"))
            summaries[name].update(transfers)
    devices = [summaries[s]["hardware"] for s in (LEFT, RIGHT)]
    for k in JOINT:
        ensure(logs[k]["training"]["workers"] == devices, "Different accelerators")
    for a, b in ((PAIR, RESTART), (PAIR, REPEAT), (EXACT, SPLIT)):
        ensure(logs[a]["training"] == logs[b]["training"], "Restart configuration differs")

    def agreement(a, b):
        mismatches = [
            i for i, (x, y) in enumerate(zip(records[a], records[b], strict=True)) if x != y
        ]
        return dict(
            matching=COUNT + 1 - len(mismatches),
            first_difference=mismatches[0] if mismatches else None,
            identical_training_log=logs[a]["trace"] == logs[b]["trace"],
        )

    pairs = Counter(" + ".join(b["source"] for b in r["batches"]) for r in logs[PAIR]["trace"])
    counts = Counter(b["source"] for r in logs[PAIR]["trace"] for b in r["batches"])
    return dict(
        steps=COUNT,
        parameters=pack.info["count"],
        batch=64,
        per_step=128,
        torch=config["torch"],
        sources=dict(sorted(counts.items())),
        pairs=dict(sorted(pairs.items())),
        mixed=sum(r["batches"][0]["source"] != r["batches"][1]["source"] for r in trace),
        state_matches={
            k: agreement(b, k) for k, b in ((RESTART, PAIR), (REPEAT, PAIR), (SPLIT, EXACT))
        },
        strict_restart=comparison(models, logs, SPLIT, EXACT),
        runs=summaries,
        comparisons={n: comparison(models, logs, n) for n in RUNS[1:]},
        files=files,
    )


def verify(files):
    record = audit.record(OUT)
    ensure(tuple(record["runs"]) == RUNS and len(record["files"]) == 28, "Unexpected paired files")
    for p, sha in record["files"].items():
        ensure(files[p] == sha, "Unexpected file " + p)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = check()
    tables.setfile(OUT, result, args.write)
    print("Agreement between runs", result["state_matches"])
