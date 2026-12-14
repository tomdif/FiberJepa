"""Repeat paired training with deterministic CUDA kernels on fixed hardware.

This launch mode is for diagnosing restart drift. It does not remove the
differences between hardware types, library builds or reduction orders.
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import distributed, duplex
from .download import digest
from .robot_data import ensure


class Repeatable(duplex.Pair):
    def configure(self, spec, a, sets):
        spec["deterministic"] = dict(
            algorithms=torch.are_deterministic_algorithms_enabled(),
            cudnn=torch.backends.cudnn.deterministic,
            math_attention=True,
            cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        )
        spec["sources"]["experiments/multimodal/deterministic.py"] = digest(Path(__file__))
        super().configure(spec, a, sets)


def run(a, link):
    ensure(sys.byteorder == "little", "Expected little-endian FP32 streams")
    end = a.stop if a.stop is not None and a.stop < a.steps else a.steps
    path = a.logs.parent / "duplex" / a.name / f"rank{link.rank}_{end}.json"
    ensure(not path.exists(), "Receipt exists")
    device = torch.device(a.device)
    if device.type == "cuda":
        device = torch.device("cuda", device.index or 0)
        a.device = str(device)
    distributed.train.fit(a, replicas=Repeatable(device, a.batches_per_step, link))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        import json

        json.dump(dict(rank=link.rank, records=link.records), f, allow_nan=False, indent=2)
        f.write("\n")


def main():
    ensure(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
        "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launch",
    )
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    parser = distributed.parser()
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    link = duplex.Link(args.rank, sys.stdin.buffer, sys.stdout.buffer)
    with contextlib.redirect_stdout(sys.stderr), sdpa_kernel(SDPBackend.MATH):
        run(args, link)


if __name__ == "__main__":
    main()
