"""Check paired transport, sparse gradients and failure paths without a network service."""

import io
import socket
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from experiments.multimodal import duplex
from tools import paired_workers


def test_invalid_packets_fail_closed():
    with pytest.raises(EOFError):
        duplex.Link(1, io.BytesIO(b"x" * 20), io.BytesIO()).exchange("x", b"ab")
    sent = io.BytesIO()
    with pytest.raises(EOFError):
        duplex.Link(0, io.BytesIO(), sent).exchange("label", b"xy")
    frame = sent.getvalue()
    for label, data, raw, pattern in (
        ("label", b"xy", frame[:-1] + b"z", "Corrupt"),
        ("different", b"xy", frame, "Different"),
        ("label", b"xyz", frame, "Different"),
    ):
        with pytest.raises(ValueError, match=pattern):
            duplex.Link(1, io.BytesIO(raw), io.BytesIO()).exchange(label, data)


def test_local_two_stream_sparse_buckets():
    def run(conn, rank):
        conn.settimeout(15)
        with conn.makefile("rb") as r, conn.makefile("wb") as w:
            link = duplex.Link(rank, r, w)
            pair = duplex.Pair(torch.device("cpu"), 2, link)
            assert link.pair(f"node{rank}") == ["node0", "node1"]
            pair.check({"seed": 71})
            ps = [torch.nn.Parameter(torch.ones(75000)) for _ in range(4)]
            ps[rank].grad = torch.ones_like(ps[rank]) * (rank + 1)
            ps[2].grad = torch.ones_like(ps[2]) * (rank + 1)
            pair.average(ps)
            assert ps[-1].grad is None
            for p, v in zip(ps[:3], (0.5, 1, 1.5), strict=True):
                assert torch.all(p.grad == v)
            with pytest.raises(ValueError, match="disagree"):
                pair.check({"seed": rank})
            return link.payload, link.index

    a, b = socket.socketpair()
    with a, b, ThreadPoolExecutor(max_workers=2) as pool:
        left = pool.submit(run, a, 0)
        right = pool.submit(run, b, 1)
        assert left.result() == right.result()


def test_relay():
    a = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.buffer.write(b'a'*100);sys.stdout.flush();assert sys.stdin.buffer.read(100)==b'b'*100",
    ]
    b = [
        sys.executable,
        "-c",
        "import sys; assert sys.stdin.buffer.read(100)==b'a'*100;sys.stdout.buffer.write(b'b'*100)",
    ]
    assert paired_workers.connect(a, b, timeout=15) == [100, 100]
    with pytest.raises(ValueError):
        paired_workers.argv('"command"')
    with pytest.raises(ValueError):
        paired_workers.argv('[""]')
    assert paired_workers.argv('["python","-m","training"]') == ["python", "-m", "training"]
