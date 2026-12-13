"""Tests of local inverse estimation, fixed search costs and failure modes."""

from types import SimpleNamespace

import pytest
import torch

from fiber import placement, secants, uncertainty
from fiber.shared.lens import View
from fiber.shared.roles import unit_angle


def example(n):
    state = torch.zeros(n, 6)
    state[:, 4] = 1
    signal = torch.ones(n)
    return View(
        state,
        state.clone(),
        torch.full((n, 9), 0.2),
        torch.zeros(n, 15, 2),
        torch.zeros(n, 2, 5),
        signal,
        signal.clone(),
        signal,
        signal,
        signal,
    )


def test_neighborhood_keeps_all_siblings_and_no_foreign_actions():
    idx = torch.tensor([[0, 126, 139, 8]])
    ids = secants.relatives(idx, 140, 12)
    assert ids.shape == (1, 4, 12)
    for chosen, group in zip(idx[0].tolist(), ids[0].tolist(), strict=True):
        expected = list(range(chosen % 12, 140, 12))
        assert group[: len(expected)] == expected
        assert all(x == chosen for x in group[len(expected) :])


def test_rotation_wraps_both_ways():
    here = torch.deg2rad(torch.tensor([179.0, -179.0]))
    origin = torch.cat((torch.zeros(2, 2), unit_angle(here)), -1)
    target = torch.cat((torch.ones(2, 2), unit_angle(-here)), -1)
    d = secants.displacement(origin, target, torch.full((2,), 0.2), torch.ones(2))
    assert torch.equal(d[:, :2], torch.full((2, 2), 5.0))
    assert torch.allclose(d[:, 2].rad2deg(), torch.tensor([2.0, -2.0]), atol=1e-4)


def test_ridge_handles_a_flat_response_and_steers_a_linear_one():
    goal = torch.tensor([0.25, -0.5, 0.125])
    no_effect = torch.zeros(7, 3)
    cfg = secants.DEFAULT
    assert not secants.fit(no_effect, goal, cfg).any()
    obs = torch.tensor([[0.2, 0.1, 0.0], [0, 0.1, 0], [0, 0, -0.1], [0, 0, 0.1]])
    delta = secants.fit(obs, goal, cfg) @ obs
    assert (goal - delta).norm() < goal.norm() < (goal + delta).norm()
    with pytest.raises(ValueError):
        secants.Correction(ridge=0)


def test_step_has_zero_actuator_sum_and_bounded_rms():
    rng = torch.Generator().manual_seed(99)
    v = example(3)
    v.goal[:, 2:4] = 0.5
    bank = torch.randn(3, 140, 10, 5, generator=rng)
    outcome = torch.randn(3, 140, 4, generator=rng)
    indices = torch.randint(140, (3, 12), generator=rng)
    step = secants.direction(v, bank, outcome, indices, secants.DEFAULT)
    assert step.shape == (3, 12, 10, 5)
    assert step.sum(-2).abs().max() < 1e-6
    assert 0.07 < step.square().mean(-2).sqrt().max() <= 0.080001
    noise = torch.randn(128, 10, 5, generator=rng)
    for cfg in list(secants.TRIALS.values())[1:]:
        mixed = secants.mix(step, noise, cfg)
        assert mixed.shape == (3, 128, 10, 5)
        assert torch.equal(mixed[:, :12], noise[None, :12].expand(3, -1, -1, -1))
        assert torch.equal(mixed[:, -12:], noise[None, -12:].expand(3, -1, -1, -1))


def test_stores_predictions_without_changing_the_score(monkeypatch):
    n, width = 3, 128
    view = example(n)
    view.active[:] = torch.linspace(0, 1, n)
    rng = torch.Generator().manual_seed(30)
    predicted = torch.randn(n, width, 10, 6, generator=rng)
    value = torch.rand(n, width, generator=rng)
    for obj in (secants, placement):
        monkeypatch.setattr(obj, "predicted", lambda *a: predicted)
        monkeypatch.setattr(obj, "evaluate_paths", lambda *a: value)
    actor = SimpleNamespace(
        rule=SimpleNamespace(local_bias=0.3, drift=0.4, image=0.05, keep_angle=1.4, effect=0.2),
        cost_rule=None,
        lens=SimpleNamespace(local=None),
        preference=placement.TRIALS["wide"],
        net=None,
    )
    base = torch.rand(n, 10, 5, generator=rng)
    bank = torch.rand(n, width, 10, 5, generator=rng)
    args = (actor, None, None, None, None, view, base, bank)
    score, outcome = secants.forecast(*args)
    assert torch.equal(score, placement.score(*args))
    assert torch.equal(outcome, predicted[:, :, -1, 2:])


def test_budget_and_no_trust_preserve_the_original_search(monkeypatch):
    n = 2
    v = example(n)
    v.active.zero_()
    observations = []

    def score(x, g, h, m, view, base, bank):
        observations.append(bank.clone())
        return bank.square().sum((-1, -2))

    def forecast(obj, *args):
        bank = args[-1]
        return score(*args), bank[:, :, 0, :4]

    monkeypatch.setattr(secants, "forecast", forecast)
    rng = torch.Generator().manual_seed(31)
    policy = SimpleNamespace(
        recipe=SimpleNamespace(elite=12),
        score=score,
        parents=torch.arange(128) % 12,
        risk=uncertainty.TRIALS["pose"],
        signs=torch.tensor(uncertainty.SIGNS),
        secants=secants.DEFAULT,
    )
    x = torch.zeros(n, 8)
    h = torch.zeros(n, 5, 5)
    bank = torch.randn(n, 129, 5, 5, generator=rng)
    noise = torch.randn(4, 128, 5, 5, generator=rng)
    args = policy, x, x, h, x, v, h, bank, noise
    original = uncertainty.refine(*args)
    proposed = secants.refine(*args)
    assert torch.equal(original, proposed)
    assert len(observations) == 10
    assert all(torch.equal(a, b) for a, b in zip(observations[:5], observations[5:], strict=True))
    assert sum(a.size(0) * a.size(1) for a in observations[5:]) == n * 641
