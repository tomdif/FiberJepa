"""Offline tests. No D-JEPA data, checkpoints or third-party code required."""

import numpy as np
import pytest
import torch

from experiments.decision.analysis import selected
from experiments.reaching.choose import KEYS, select
from experiments.reaching.inputs import MODELS, features
from experiments.reaching.report import analyze


def test_terminal_inputs_are_per_candidate_and_ignore_other_times():
    x = {w + "_future": torch.randn(2, 5, 5, 192) for w in MODELS}
    x.update({w + "_goal": torch.randn(2, 192) for w in MODELS})
    ranks = torch.rand(2, 5, 2)
    f = features(x, ranks)
    assert f.shape == (2, 5, 386)
    torch.testing.assert_close(f[..., 384:], ranks)
    for w in MODELS:
        x[w + "_future"][:, :, :4].zero_()
    assert torch.equal(features(x, ranks), f)


def test_literal_id_wins_even_when_reordered():
    ids = torch.tensor([[52, 21, 4], [42, 6, 1]])
    score = torch.tensor([[0.5, 0.5, 0.1], [0.5, 0.1, 0.8]])
    y = np.array([[0, 1, 0], [0, 1, 0]])
    for perm in ([0, 1, 2], [1, 2, 0]):
        choice, ties = select(score[:, perm], ids[:, perm])
        assert ties == 1 and choice.tolist() == [21, 1]
        assert selected(ids.numpy(), choice[:, None].numpy(), y).tolist() == [[1], [0]]
    with pytest.raises(ValueError, match="Scoring"):
        select(score * torch.nan, ids)


def test_anonymous_comparisons_have_one_row_per_input():
    a = "".join("1" if key == "terminal_region" else "0" for key in KEYS)
    b = "".join("1" if key == "reacher_relation" else "0" for key in KEYS)
    d = dict(patterns={"42": {a: 3, b: 1}}, reachable=4, all_good=0)
    result = analyze(d, 4, 42, 100)
    q = result["paired"]["terminal_region__reacher_relation"]
    assert (q["wins"], q["losses"], q["pp"]) == (3, 1, 50.0)
    with pytest.raises(ValueError, match="Bank coverage"):
        analyze(d, 5, 42, 100)
