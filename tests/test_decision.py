from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.decision.analysis import binomial, selected, summarize
from experiments.decision.signals import inputs, profile, rank
from experiments.decision.study import TAGS, restrict


def sample():
    rng = torch.Generator().manual_seed(58)

    def normal(*shape):
        return torch.randn(*shape, generator=rng)

    features = normal(3, 63, 386)
    features[..., -2:] = torch.rand(3, 63, 2, generator=rng)
    return dict(
        features=features,
        candidate_actions=normal(3, 63, 25, 2),
        lewm_future=normal(3, 63, 5, 192),
        tdjepa_future=normal(3, 63, 5, 192),
        lewm_goal=normal(3, 192),
        tdjepa_goal=normal(3, 192),
        start_ids=torch.zeros(3),
    )


def test_identifier_agnostic_views_and_permutation():
    q = sample()
    assert list(restrict(q, "terminal")) == ["features"]
    assert list(restrict(q, "bare")) == ["candidate_actions"]
    idx = torch.arange(62, -1, -1)
    for view in ("terminal", "trajectory", "bare", "commands", "full"):
        a = restrict(q, view)
        z = inputs(a, view)
        b = {k: v if k.endswith("_goal") else v[:, idx] for k, v in a.items()}
        torch.testing.assert_close(z[:, idx], inputs(b, view), atol=1.0e-5, rtol=1.0e-5)
    a = rank(torch.tensor([[11.0, 3.0, 8.0, 8.0]]))
    torch.testing.assert_close(a, torch.tensor([[1.0, 0.0, 0.5, 0.5]]))


def test_response_neighborhood_has_no_self_vote():
    q = sample()
    success = torch.zeros(3, 63)
    success[:, 14] = 1
    reply = profile(q, success)
    assert reply.shape == (3, 63, 36)
    assert not reply[:, 14].any() and reply.amax() > 0
    torch.testing.assert_close(profile(q, torch.ones_like(success)), torch.ones_like(reply))


def test_recover_ids_even_when_candidates_are_shuffled():
    ids = np.array([[901, 411, 101], [90, 80, 40]])
    choice = np.array([[411, 101], [40, 90]])
    yes = np.array([[1, 1, 0], [1, 0, 0]])
    np.testing.assert_array_equal(selected(ids, choice, yes), [[1, 0], [0, 1]])
    with pytest.raises(ValueError, match="Unknown ID"):
        selected(ids, choice + 1, yes)


def test_synthetic_selector_comparisons():
    y = np.zeros((28, len(TAGS)), np.int64)
    y[:, TAGS.index("terminal_region")] = 1
    report = summarize(y, boot=200)
    a = report["comparisons"]["terminal_region__d_jepa"]
    assert a["family_interval"] == [100.0, 100.0]
    assert report["passes_both"] and a["wins"] == 28 and a["losses"] == 0
    y[:, TAGS.index("terminal_direct")] = 1
    assert not summarize(y, boot=200)["passes_both"]
    assert binomial(0, 0) == 1.0 and binomial(3, 0) == 0.25


def test_receipts_cover_released_pairings():
    from experiments.decision.analysis import compute
    from experiments.decision.study import DOC
    from experiments.transfer.records import read

    for name, file in (("calibration", "calibration-predictions"), ("confirmation", "predictions")):
        record = read(DOC / f"{name}-counts.json")
        assert record["receipt"] == read(DOC / f"{file}.json")
        report = compute(record, details=False)
        assert report["by_fit"] == read(DOC / f"{name}.json")["by_fit"]
    orders = record["receipt"]["order"]
    assert sum(s["order_changes"] for fit in orders.values() for s in fit.values()) == 1
    assert all(
        fit[v]["order_changes"] == 0
        for fit in orders.values()
        for v in ("terminal_direct", "terminal_region")
    )
    first = report["by_fit"]["11817"]
    assert (
        first["terminal_region"] == 246
        and first["d_jepa"] == 223
        and first["terminal_direct"] == 245
    )
