"""Boundary behavior and the exact origins of paired stream swaps."""

import numpy as np
import pytest
import torch

from experiments.multimodal import reference_eval as ev
from experiments.multimodal import reference_report as report
from fiberjepa.agreement import Agreement
from fiberjepa.reference import AgreementReference


def test_reference_conservative_rank_and_boundaries():
    a = torch.tensor([[1.0, i, 0.0, 0.0] for i in range(1, 20)])
    obs = Agreement(ev.LABELS, a / a.sum(1, keepdims=True))
    rule = AgreementReference.fit(obs)
    assert rule.cutoff == pytest.approx(np.log(18))
    assert rule.count == 19
    assert rule.decide(obs).tolist() == [0] * 18 + [1]
    with pytest.raises(ValueError, match="Different sensor"):
        rule.decide(Agreement(("consistent", "wrist", "state", "rgb"), obs.probabilities))
    with pytest.raises(ValueError, match="Too few"):
        AgreementReference.fit(obs, tail=0.001)
    with pytest.raises(ValueError, match="probability"):
        AgreementReference.fit(obs, tail=True)
    with pytest.raises(ValueError, match="agreement"):
        AgreementReference.fit(Agreement(ev.LABELS, obs.probabilities * 2))
    clear = Agreement(ev.LABELS, torch.tensor([[1.0, 0, 0, 0]] * 19))
    rule = AgreementReference.fit(clear)
    assert rule.cutoff == 0.0
    trial = Agreement(ev.LABELS, torch.tensor([[0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 0.0, 0.0]]))
    assert rule.decide(trial).tolist() == [2, 0]


def test_samples_are_disjoint_and_correctly_shifted():
    support = ev.layout("support")
    assert len(set(support["scene"])) == 192
    for key, n in (("between", 283), ("same", 436), ("shift", 567)):
        x = ev.layout(key)
        assert len(x["row"]) == 8 * n
        assert not set(support["scene"]) & set(x["scene"])
        assert not set(support["episode"]) & set(x["episode"])
        assert len(set(x["scene"])) == n * (2 if key == "between" else 1)
        assert len(set(x["episode"])) == n * (1 if key == "shift" else 2)
        assert ((x["row"][1::2] % 48 - x["row"][::2] % 48) == (19 if key == "shift" else 0)).all()


def test_counts_are_balanced_and_pairs_are_units():
    ref = AgreementReference(ev.LABELS, 0.0, 10, 0.1)
    y = np.repeat(np.eye(4, dtype=np.float32)[None], 16, axis=0)
    y[:8] = [1, 0, 0, 0]
    rows, a, b = report.compare(ref, y, np.repeat([0, 1], 8), draws=30)
    assert rows["reference"]["balanced"] == 0.75
    assert rows["changes"]["balanced"]["units"] == 2
    assert a.tolist() == b.tolist() == [0.5, 1.0]
