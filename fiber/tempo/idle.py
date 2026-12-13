"""Omit unused CPU forecasts when every observation already calls for braking."""

from __future__ import annotations

import weakref

import torch

from fiber.pro.policy import Packed

from .controller import TempoPolicy
from .host import _HostSolver
from .search import TempoSearch


def _draw(count, search):
    """Advance the CPU generator just as a complete search would."""
    n, keep = search.n, search.keep
    fresh = 3 * n // 4
    torch.rand(count, fresh, 14, device=search.device)
    torch.randn(count, fresh, 2, 7, device=search.device)
    for candidates in (n // 4, n):
        torch.randn(count, candidates - keep, 2, len(search.basis), device=search.device)
        torch.rand(count, candidates - keep, 1, 1, device=search.device)


class _WhenMoving:
    cap = None

    def __init__(self, policy):
        self.policy = weakref.ref(policy)
        self.solver = policy.solver
        self.skipped = 0
        self.last_skip = False

    def solve(self, x, g, warm, scale):
        policy = self.policy()
        if policy is None:
            raise RuntimeError("Tempo controller has been released")
        self.last_skip = bool(policy.braking.all())
        if self.last_skip:
            _draw(len(x), policy.search)
            self.skipped += 1
            # The parent selects its brake and retains all warm starts. No
            # cost was evaluated. Make missing telemetry explicit.
            return warm, torch.full_like(scale, float("nan"))
        return self.solver.solve(x, g, warm, scale)


@torch.no_grad()
def skip_braked(policy: TempoPolicy) -> TempoPolicy:
    """Use after optional tracing. The default controller always plans.

    The brake, observation update and escape logic execute every tick. If
    every member of this CPU batch is braking, no trajectories are scored.
    Then `solver.last_skip` is true and `last_cost` is NaN. On the next
    frame the controller can resume the ordinary search immediately.
    """
    if type(policy) is not TempoPolicy or policy.device.type != "cpu":
        raise ValueError("Expected a CPU TempoPolicy")
    if type(policy.solver) not in (Packed, _HostSolver) or type(policy.search) is not TempoSearch:
        raise ValueError("Expected the standard or traced solver")
    s = policy.search
    x = torch.zeros(policy.n, 15)
    x[:, :4] = 111.5
    x[:, 4] = 1.0
    warm = torch.zeros(policy.n, s.keep, s.h, 2)
    scale = torch.full((policy.n,), float(s.scale))
    with torch.random.fork_rng(devices=[]):
        before = torch.get_rng_state()
        policy.solver.solve(x, x[:, :6].clone(), warm, scale)
        after = torch.get_rng_state()
        torch.set_rng_state(before)
        _draw(policy.n, s)
        if not torch.equal(torch.get_rng_state(), after):
            raise RuntimeError("Local search and fast brake draw different random streams")
    policy.solver = _WhenMoving(policy)
    return policy
