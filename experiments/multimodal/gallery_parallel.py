"""Run one global contrastive objective with distinct examples per GPU.

Use torchrun on a cluster. The optional link mode uses two authenticated
processes on the same trusted data. This diagnostic builds the full inputs on
CPU for verification. Only the owned shard enters each worker's cached model.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from fiber.multimodal import load_checkpoint
from fiber.multimodal.training import paired

from . import (
    audit,
    chunked_check,
    distributed,
    duplex,
    spoken,
    spoken_objective,
    train,
)
from . import gallery_memory as protocol
from .download import digest
from .robot_data import ensure

REPEATS = 6
OUTPUT = audit.PAPER / "gallery_parallel"


@dataclass(frozen=True)
class Gather:
    replicas: distributed.Replicas

    @property
    def rank(self):
        return self.replicas.rank

    @property
    def world(self):
        return self.replicas.world

    def gather(self, local):
        if isinstance(self.replicas, duplex.Pair):
            # A pair of trusted processes over an authenticated connection.
            ensure(
                sys.byteorder == "little" and local.dtype == torch.float32,
                "Float32 stream expected",
            )
            data = local.detach().cpu().numpy()
            raw = self.replicas.link.exchange(f"gather {data.shape}", data.tobytes())
            peer = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy().reshape(data.shape)).to(
                local.device
            )
            return torch.cat((local, peer) if self.rank == 0 else (peer, local))
        if self.world == 1:
            return local
        result = [torch.empty_like(local) for _ in range(self.world)]
        dist.all_gather(result, local)
        return torch.cat(result)

    def backward(self, net, part, *, omit, microbatch, tile, bf16=False):
        """Write the gradient of a single global mean. Caller clips and steps once."""
        self.replicas.check(
            dict(
                keys=list(part),
                omit=omit,
                precision=bf16,
                tile=tile,
                latent=net.config.latent,
                rows=len(next(iter(part.values())).values),
                clean=all(p.grad is None for p in net.parameters()),
            )
        )
        ensure(all(p.grad is None for p in net.parameters()), "Clear gradients before reduction")
        metrics = paired.backward_paired(
            net, part, omit=omit, microbatch=microbatch, tile=tile, peers=self, bf16=bf16
        )
        # 'average' divides by count for independent batches. Here the loss already
        # includes 1/N for the global batch, so undo that divisor before reduction.
        for p in net.parameters():
            if p.grad is not None:
                p.grad.mul_(self.replicas.count)
        self.replicas.average(net.parameters())
        return metrics


def gradient(net):
    active = [name for name, p in net.named_parameters() if p.grad is not None]
    return active, torch.cat(
        [p.grad.detach().cpu().flatten() for p in net.parameters() if p.grad is not None]
    )


def config():
    return dict(
        check=digest(Path(__file__)),
        replicas=digest(Path(distributed.__file__)),
        transport=digest(Path(duplex.__file__)),
        recipe=protocol.specification(),
        steps=REPEATS,
        lr=0.00015,
        precision="fp32",
        clip=1.0,
        weight_decay=0.01,
    )


def run(replicas, out):
    group = Gather(replicas)
    device = replicas.device
    train.setup(device, protocol.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = config()
    count = protocol.BATCH
    ensure(count % group.world == 0, "Use an equal number of positives per worker")
    file = out / f"rank{group.rank}.json"
    ensure(not file.exists(), "Choose a fresh destination")
    pack = load_checkpoint(
        audit.MODELS / (protocol.NAME + ".pt"), device=device, sha256=protocol.SHA
    )
    model = pack.model.train()
    opt = torch.optim.AdamW(
        model.parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"], foreach=False
    )
    start = distributed.fingerprint(model)
    replicas.check(dict(start=start, spec=spec))
    dataset = spoken.load("train")
    width = count // group.world
    owned = slice(width * group.rank, width * (group.rank + 1))
    records = []
    for index in range(REPEATS):
        omit = spoken.MODALITIES[index % 3]
        raw = dataset.sample(count, protocol.SEED + index, "cpu")
        _, fixture = protocol.move(raw, torch.device("cpu"))
        replicas.check(fixture)
        part = {k: paired._sample(s, owned) for k, s in raw.items()}
        x, _ = protocol.move(part, device)
        before = distributed.fingerprint(model)
        comparison = None
        if group.rank == 0:
            # Independent full-batch backward on this step's exact synchronized weights.
            full, _ = protocol.move(raw, device)
            opt.zero_grad(set_to_none=True)
            cost, _ = spoken_objective.batch(model, full, omit=omit)
            cost.backward()
            active, expected = gradient(model)
            original = float(cost.detach())
            del full, cost
        opt.zero_grad(set_to_none=True)
        metrics = group.backward(model, x, omit=omit, microbatch=protocol.MICRO, tile=64)
        if group.rank == 0:
            current, value = gradient(model)
            ensure(active == current, "Unmatched active parameters")
            comparison = dict(dense=original, gradient=chunked_check.diff(expected, value))
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), spec["clip"], error_if_nonfinite=True
        )
        opt.step()
        after = distributed.fingerprint(model)
        replicas.check(dict(previous=before, step=index + 1, parameters=after))
        row = dict(
            step=index + 1,
            source=fixture,
            omitted=omit,
            before=before,
            after=after,
            loss=float(metrics["loss"]),
            norm=float(norm),
            audit=comparison,
        )
        records.append(row)
        print(index + 1, omit, row["loss"], row["norm"], comparison, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    link = replicas.link if isinstance(replicas, duplex.Pair) else None
    with file.open("x") as f:
        json.dump(
            dict(
                rank=group.rank,
                world=group.world,
                local=width,
                start=start,
                spec=spec,
                rows=records,
                bytes_sent=link.payload if link else None,
                packets=link.index if link else None,
                device=torch.cuda.get_device_name(device),
                torch=str(torch.__version__),
            ),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


def verify(folder):
    left, right = [audit.record(folder / f"rank{r}.json") for r in range(2)]
    ensure(
        left["rank"] == 0 and right["rank"] == 1 and left["device"] != right["device"], "Workers"
    )
    ensure(
        left["spec"] == right["spec"] == config() and left["start"] == right["start"],
        "Training setup",
    )
    ensure(
        left["world"] == right["world"] == 2
        and left["local"] == right["local"] == protocol.BATCH // 2,
        "Shard sizes",
    )
    ensure(
        left["bytes_sent"] == right["bytes_sent"] > 0 and left["packets"] == right["packets"] > 0,
        "Link",
    )
    expected = left["start"]
    errors = []
    ensure(len(left["rows"]) == REPEATS, "Missing updates")
    for i, (a, b) in enumerate(zip(left["rows"], right["rows"], strict=True)):
        ensure(
            a["step"] == b["step"] == i + 1
            and a["before"] == b["before"] == expected
            and a["after"] == b["after"] != expected,
            "State sequence",
        )
        ensure(
            a["omitted"] == b["omitted"] == spoken.MODALITIES[i % 3] and a["source"] == b["source"],
            "Input sequence",
        )
        ensure(
            b["audit"] is None
            and abs(a["loss"] - b["loss"]) < 1e-4
            and abs(a["norm"] - b["norm"]) < 1e-4,
            "Unequal workers",
        )
        delta = a["audit"]["gradient"]["relative"]
        ensure(
            0 <= delta < 1e-3 and abs(a["loss"] - a["audit"]["dense"]) < 1e-4,
            "Unexpected dense difference",
        )
        errors.append(delta)
        expected = a["after"]
    print("Matched", len(errors), "updates. Worst relative gradient error", max(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    worker = parser.add_mutually_exclusive_group()
    worker.add_argument("--rank", type=int, choices=(0, 1))
    worker.add_argument("--native", action="store_true")
    args = parser.parse_args()
    if args.native:
        gpu = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(gpu)
        dist.init_process_group("nccl")
        try:
            run(distributed.Replicas(torch.device("cuda", gpu), dist.get_world_size()), args.out)
        finally:
            dist.destroy_process_group()
    elif args.rank is not None:
        link = duplex.Link(args.rank, sys.stdin.buffer, sys.stdout.buffer)
        with contextlib.redirect_stdout(sys.stderr):
            run(duplex.Pair(torch.device("cuda:0"), 2, link), args.out)
    else:
        verify(args.out)
