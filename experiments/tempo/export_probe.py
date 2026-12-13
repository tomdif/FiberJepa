"""Small CPU compatibility check. Excludes images, goal alignment and setup from search times."""

from __future__ import annotations

import statistics
import time

import torch

from fiber.tempo.controller import TempoPolicy


class Wrapper(torch.nn.Module):
    def __init__(self, s):
        super().__init__()
        self.search = s
        self.net = s.m
        self.clock = s.critic
        self.flow = s.flow

    def forward(self, x, g, w, k, left, offset, radius, rim):
        s = self.search
        s.left = left
        s.m.offset = offset
        s.m.radius = radius
        s.m.rim = rim
        return s(x, g, w, k)


@torch.no_grad()
def measure():
    torch.set_num_threads(1)
    torch.manual_seed(6848)
    p = TempoPolicy()
    s = p.search
    print(torch.__version__)
    x = torch.zeros(1, 15)
    x[:, :4] = 111.5
    x[:, 4] = 1.0
    m = Wrapper(s).eval()
    a = (
        x,
        x[:, :6].clone(),
        torch.zeros(1, s.keep, s.h, 2),
        torch.tensor([float(s.scale)]),
        s.left,
        s.m.offset,
        s.m.radius,
        s.m.rim,
    )
    t = time.perf_counter()
    y = torch.export.export(m, a, strict=False)
    print("Export time (s), nodes", time.perf_counter() - t, len(list(y.graph.nodes)))
    y = y.module()
    a = a[:4] + (torch.tensor(9.0), a[5] + 2, a[6] + 1, a[7] + 3)

    def apply(f):
        torch.manual_seed(61)
        d = []
        for _ in range(20):
            t = time.perf_counter()
            out = f(*a)
            d.append(time.perf_counter() - t)
        print("Median search (ms)", round(statistics.median(d) * 1000, 2))
        return (*out, torch.random.get_rng_state())

    q = apply(m)
    r = apply(y)
    if not all(torch.equal(a, b) for a, b in zip(q, r, strict=True)):
        raise RuntimeError("Final plans, scores or random stream differ")
    print("Final plans, scores and random stream match")


if __name__ == "__main__":
    measure()
