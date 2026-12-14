"""Two training processes on a trusted bidirectional byte stream.

Use the standard distributed trainer on a cluster. This small transport is a
correctness check for two machines that do not share a network or filesystem.
Keep stdout exclusively for binary traffic. A trusted launcher is responsible
for authentication, confidentiality, timeouts and connecting the two pipes.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import distributed, train
from .download import digest
from .robot_data import ensure

HEADER = struct.Struct(">4sII32s32s")
LIMIT = 64 << 20


class Link:
    def __init__(self, rank, reader, writer):
        ensure(rank in (0, 1), "Two distinct ranks required")
        self.rank = rank
        self.reader = reader
        self.writer = writer
        self.index = 0
        self.payload = 0
        self.records = []

    def read(self, size):
        buf = bytearray(size)
        pos = 0
        while pos < size:
            n = self.reader.readinto(memoryview(buf)[pos:])
            if not n:
                raise EOFError("Incomplete remote packet")
            pos += n
        return buf

    def exchange(self, label, data):
        length = len(data)
        ensure(0 < length <= LIMIT, "Unexpected message size")
        tag = hashlib.sha256(label.encode()).digest()

        def send():
            header = HEADER.pack(b"FJ01", self.index, length, tag, hashlib.sha256(data).digest())
            self.writer.write(header)
            self.writer.write(data)
            self.writer.flush()

        def receive():
            magic, i, n, other, expected = HEADER.unpack(self.read(HEADER.size))
            ensure(
                (magic, i, n, other) == (b"FJ01", self.index, length, tag), "Different collective"
            )
            raw = self.read(length)
            ensure(hashlib.sha256(raw).digest() == expected, "Corrupt packet")
            return raw

        # Order the writes so a buffer smaller than a gradient cannot deadlock.
        if self.rank == 0:
            send()
            incoming = receive()
        else:
            incoming = receive()
            send()
        self.index += 1
        self.payload += length
        return incoming

    def pair(self, value):
        raw = value.encode("ascii")
        ensure(0 < len(raw) < 192 and b"\0" not in raw, "Invalid hardware label")
        peer = self.exchange("device", raw.ljust(192, b"\0")).rstrip(b"\0").decode("ascii")
        return [value, peer] if self.rank == 0 else [peer, value]


@dataclass(frozen=True)
class Pair(distributed.Replicas):
    link: Link

    @property
    def rank(self):
        return self.link.rank

    @property
    def world(self):
        return 2

    def check(self, obj):
        raw = hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).digest()
        ensure(self.link.exchange("identity", raw) == raw, "Workers disagree on data or weights")

    def configure(self, spec, a, sets):
        spec["workers"] = self.link.pair(spec["device"])
        spec["device"] = " + ".join(spec["workers"])
        spec["sources"]["experiments/multimodal/duplex.py"] = digest(Path(__file__))
        super().configure(spec, a, sets)

    @torch.no_grad()
    def total(self, tensor):
        ensure(tensor.dtype in (torch.int32, torch.float32), "Unexpected reduction")
        arr = tensor.cpu().contiguous().numpy()
        label = f"sum {arr.dtype} {arr.shape}"
        peer = self.link.exchange(label, arr.tobytes())
        other = torch.from_numpy(np.frombuffer(peer, dtype=arr.dtype).reshape(arr.shape))
        return tensor.add_(other.to(tensor.device))

    def verify_model(self, model, step, restart=None):
        sha = distributed.fingerprint(model)
        self.check(dict(step=step, weights=sha, resume=digest(restart) if restart else None))
        self.link.records.append(
            dict(step=step, weights=sha, packets=self.link.index, bytes_sent=self.link.payload)
        )

    def backward(self, model, sets, plan, step, g, a):
        if self.link.records[-1]["step"] != step:
            self.verify_model(model, step)
        return super().backward(model, sets, plan, step, g, a)


def run(a, link):
    ensure(sys.byteorder == "little", "Expected little-endian FP32 streams")
    end = a.stop if a.stop is not None and a.stop < a.steps else a.steps
    path = a.logs.parent / "duplex" / a.name / f"rank{link.rank}_{end}.json"
    ensure(not path.exists(), "Receipt exists")
    if torch.device(a.device).type == "cuda":
        a.device = str(torch.device("cuda", torch.device(a.device).index or 0))
    train.fit(a, replicas=Pair(torch.device(a.device), a.batches_per_step, link))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(dict(rank=link.rank, records=link.records), f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = distributed.parser()
    parser.description = __doc__
    parser.add_argument("--rank", type=int, required=True, choices=(0, 1))
    args = parser.parse_args()
    link = Link(args.rank, sys.stdin.buffer, sys.stdout.buffer)
    with contextlib.redirect_stdout(sys.stderr):
        run(args, link)
