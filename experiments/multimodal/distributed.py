"""Synchronous data-parallel multimodal training with a fixed effective batch.

Each local batch keeps its own contrastive gallery and complete interventions.
Each global step averages a fixed sequence of such batches, even if batches
on different workers exercise disjoint sensors. Only rank zero writes files.

Example on a single machine with two CPU workers:
    torchrun --standalone --nproc-per-node 2 -m experiments.multimodal.distributed \
        --name paired --domains shear speech --motion --reciprocal \
        --device cpu --precision fp32 --batches-per-step 2 --batch 32 --steps 20
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist

from . import objective, train
from .download import digest
from .robot_data import ensure

MAX_FLOATS = (8 << 20) // 4


def fingerprint(model):
    """Canonical tensor identity independent of optimizer and archive layout."""
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(str((t.dtype, tuple(t.shape))).encode("ascii"))
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def buckets(params, capacity=MAX_FLOATS):
    """Bound reduction buffers by capacity or the largest individual tensor."""
    ensure(capacity > 0, "Invalid reduction size")
    group = []
    size = 0
    for p in params:
        if group and size + p.numel() > capacity:
            yield group
            group, size = [], 0
        group.append(p)
        size += p.numel()
    if group:
        yield group


def partition(count, world, rank):
    ensure(
        world > 0 and 0 <= rank < world and count > 0 and count % world == 0,
        "Batches per step must be a positive multiple of workers",
    )
    return range(rank, count, world)


def seed_at(seed, index):
    return (seed * 10000019 + 971431 + index) % (2**63 - 1)


@dataclass(frozen=True)
class Replicas:
    device: torch.device
    count: int

    def __post_init__(self):
        partition(self.count, self.world, self.rank)

    @property
    def world(self):
        return dist.get_world_size() if dist.is_initialized() else 1

    @property
    def rank(self):
        return dist.get_rank() if dist.is_initialized() else 0

    @property
    def leader(self):
        return self.rank == 0

    def check(self, obj):
        """Exchange only a fixed-length binary digest. No Python objects on the wire."""
        if self.world == 1:
            return
        raw = hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).digest()
        token = torch.tensor(list(raw), dtype=torch.uint8, device=self.device)
        others = [torch.empty_like(token) for _ in range(self.world)]
        dist.all_gather(others, token)
        ensure(
            all(torch.equal(token, z) for z in others),
            "Workers disagree on configuration, data or weights",
        )

    def configure(self, spec, a, sets):
        spec["distributed"] = dict(
            batches_per_step=self.count,
            effective_batch=a.batch * self.count,
            contrastive_batch=a.batch,
            reduction="mean_before_global_clip",
            bucket_floats=MAX_FLOATS,
            label_sha256={
                k: hashlib.sha256(
                    json.dumps(ds.labels, ensure_ascii=False, separators=(",", ":")).encode()
                ).hexdigest()
                for k, ds in sets.items()
                if getattr(ds, "labels", None)
            },
        )
        spec["sources"]["experiments/multimodal/distributed.py"] = digest(Path(__file__))
        self.check(dict(name=a.name, spec=spec, save=a.save, stop=a.stop, resume=a.resume))

    def verify_model(self, model, step, restart=None):
        if self.world > 1:
            self.check(
                dict(
                    step=step,
                    weights=fingerprint(model),
                    resume=digest(restart) if restart else None,
                )
            )

    def total(self, tensor):
        if self.world > 1:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tensor

    @torch.no_grad()
    def average(self, params):
        """Distinguish a globally unused parameter from one with a true zero gradient.

        AdamW must skip weights that were absent from every batch. For a
        weight absent on one worker only, that worker contributes a zero.
        All workers perform the same ordered collective calls.
        """
        params = list(params)
        active = [p.grad is not None for p in params]
        if self.world > 1:
            present = torch.tensor(active, device=self.device, dtype=torch.int32)
            active = self.total(present).bool().tolist()
        live = [p for p, use in zip(params, active, strict=True) if use]
        ensure(live and all(p.dtype == torch.float32 for p in live), "Expected FP32 master weights")
        for group in buckets(live):
            block = torch.zeros(
                sum(p.numel() for p in group), dtype=torch.float32, device=self.device
            )
            views = block.split([p.numel() for p in group])
            for p, v in zip(group, views, strict=True):
                if p.grad is not None:
                    v.view_as(p).copy_(p.grad)
            self.total(block).div_(self.count)
            for p, v in zip(group, views, strict=True):
                if p.grad is None:
                    p.grad = torch.empty_like(p)
                p.grad.copy_(v.view_as(p))
            del v, views, block

    def backward(self, model, sets, plan, step, g, a):
        losses = torch.zeros(self.count, dtype=torch.float32, device=self.device)
        start = step * self.count
        for j in partition(self.count, self.world, self.rank):
            task, secondary = plan[start + j]
            g.manual_seed(seed_at(a.seed, start + j))
            with torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16, enabled=a.precision == "bf16"
            ):
                loss, _ = objective.batch_loss(
                    model,
                    sets[task],
                    a.batch,
                    g,
                    secondary=secondary,
                    aggregate_only=a.aggregate_only,
                    reciprocal=a.reciprocal,
                    matcher=train.matcher(
                        a.alignment, model.config.latent, self.device, a.seed, start + j
                    ),
                )
            loss.backward()
            losses[j] = loss.detach().float()
        self.total(losses)
        self.average(model.parameters())
        return {"loss": losses.mean(), **{f"loss_{j}": v for j, v in enumerate(losses.unbind())}}

    def description(self, plan, step):
        block = plan[step * self.count : (step + 1) * self.count]
        return dict(workers=self.world, batches=[dict(source=k, secondary=b) for k, b in block])


def launch(a):
    workers = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    partition(a.batches_per_step, workers, rank)
    device = torch.device(a.device)
    ensure(device.type in ("cuda", "cpu"), "Select CPU or CUDA")
    backend = "gloo"
    if device.type == "cuda":
        local = int(os.environ.get("LOCAL_RANK", str(device.index or 0)))
        ensure(
            device.index is None or local == device.index,
            "Use --device cuda and one worker per GPU",
        )
        device = torch.device("cuda", local)
        torch.cuda.set_device(device)
        a.device = str(device)
        backend = "nccl"
    if workers > 1:
        dist.init_process_group(backend=backend, init_method="env://")
    try:
        train.fit(a, replicas=Replicas(device, a.batches_per_step))
        if workers > 1:
            dist.barrier()
    finally:
        if workers > 1 and dist.is_initialized():
            dist.destroy_process_group()


def parser():
    p = train.parser()
    p.description = __doc__
    p.add_argument(
        "--batches-per-step",
        type=int,
        required=True,
        help="Total independent batches in a single synchronized update",
    )
    return p


if __name__ == "__main__":
    launch(parser().parse_args())
