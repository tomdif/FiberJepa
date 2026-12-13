from types import SimpleNamespace

import pytest
import torch

from fiber.tempo.idle import _draw, _WhenMoving, skip_braked


def test_consumes_all_four_perturbation_draws_after_both_proposal_draws():
    from fiber.pro.search import ArcSearch

    s = SimpleNamespace(n=192, keep=8, device=torch.device("cpu"), basis=torch.ones(6, 14))
    for b in (1, 2, 40):
        with torch.random.fork_rng(devices=[]):
            before = torch.get_rng_state()
            torch.rand(b, 144, 14)
            torch.randn(b, 144, 2, 7)
            for n in (48, 192):
                ArcSearch.perturb(s, torch.zeros(b, 8, 14, 2), n, 0.2)
            after = torch.get_rng_state()
            torch.set_rng_state(before)
            _draw(b, s)
            assert torch.equal(torch.get_rng_state(), after)


class Owner:
    def __init__(self):
        self.solver = SimpleNamespace(solve=self.solve)
        self.braking = torch.tensor([True, True])
        self.search = SimpleNamespace(
            n=192, keep=8, device=torch.device("cpu"), basis=torch.ones(6, 14)
        )

    def solve(self, x, g, warm, scale):
        _draw(len(x), self.search)
        return warm + 2.0, scale


def test_one_moving_row_resumes_all_searches():
    p = Owner()
    engine = _WhenMoving(p)
    args = torch.zeros(2, 15), torch.zeros(2, 6), torch.ones(2, 8, 14, 2), torch.ones(2)
    seq, cost = engine.solve(*args)
    assert engine.last_skip and engine.skipped == 1
    assert seq is args[2] and cost.isnan().all()
    p.braking[1] = False
    seq, cost = engine.solve(*args)
    assert not engine.last_skip and engine.skipped == 1
    assert (seq == 3).all() and (cost == 1).all()
    with pytest.raises(ValueError):
        skip_braked(p)
