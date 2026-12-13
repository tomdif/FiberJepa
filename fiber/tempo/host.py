"""Optional fixed-batch CPU trace of the unmodified two-stage Tempo search."""

from __future__ import annotations

import warnings

import torch

from .controller import TempoPolicy
from .search import TempoSearch


class _HostSolver:
    cap = None

    def __init__(self, search, count):
        self.planner = search
        self.count = count
        x = torch.zeros(count, 15)
        x[:, :4] = 111.5
        x[:, 4] = 1
        g = x[:, :6].clone()
        warm = torch.zeros(count, search.keep, search.h, 2)
        scale = torch.full((count,), float(search.scale))
        inputs = (x, g, warm, scale, *self.dynamic())

        def forward(x, g, warm, scale, left, offset, radius, rim):
            # Bind all mutable tensors explicitly. The goal calibration and
            # deadline are different on subsequent decisions.
            search.left = left
            search.m.offset = offset
            search.m.radius = radius
            search.m.rim = rim
            return search(x, g, warm, scale)

        with warnings.catch_warnings():
            # Batch, model architecture and solver limits are fixed here.
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
            self.schedule = torch.jit.trace(forward, inputs, check_trace=False)
        # Warm the graph, then compare all retained paths and the RNG state on
        # a second geometry. Do not consume a single deployment noise draw.
        self.schedule(*inputs)
        self.schedule(*inputs)
        alternative = (torch.tensor(5.0), inputs[5] + 2, inputs[6] + 1, inputs[7] + 3)
        before = torch.random.get_rng_state()
        try:
            expected = forward(*inputs[:4], *alternative)
            after = torch.random.get_rng_state()
            torch.random.set_rng_state(before)
            actual = self.schedule(*inputs[:4], *alternative)
            matches = all(torch.equal(x, y) for x, y in zip(expected, actual, strict=True))
            if not matches or not torch.equal(after, torch.random.get_rng_state()):
                raise RuntimeError("This CPU backend changed Tempo paths or random draws")
        finally:
            search.left, search.m.offset, search.m.radius, search.m.rim = inputs[4:]

    def dynamic(self):
        s = self.planner
        return s.left, s.m.offset, s.m.radius, s.m.rim

    def solve(self, x, g, warm, scale):
        if x.shape != (self.count, 15) or x.device.type != "cpu" or x.dtype != torch.float32:
            raise ValueError("Expected the fixed float32 CPU batch used to build the trace")
        return self.schedule(x, g, warm, scale, *self.dynamic())


@torch.no_grad()
def trace_cpu(policy: TempoPolicy) -> TempoPolicy:
    """Install a fixed-batch traced solver in place and return the same policy.

    Run once after construction and before deployment. Set the desired PyTorch
    thread count separately. The trace is local to this model and batch size.
    Rebuild it after changing parameters, planner options or device. Camera
    calibration and deadlines continue to update normally.
    """
    if type(policy) is not TempoPolicy or policy.device.type != "cpu":
        raise ValueError("Only a standard CPU TempoPolicy is supported")
    if type(policy.search) is not TempoSearch or any(p.requires_grad for p in policy.parameters()):
        raise ValueError("Expected the frozen Tempo search")
    with torch.random.fork_rng(devices=[]):
        solver = _HostSolver(policy.search, policy.n)
    policy.solver = solver
    return policy
