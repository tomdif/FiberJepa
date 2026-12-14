"""Cluster bootstrap invariants and failure checks for predictive comparisons."""

import numpy as np
import pytest

from experiments.multimodal import contrasts as c
from experiments.multimodal import evidence


def test_paired_agrees_with_independent_scalar_reference():
    x = np.asarray([1, 2, 3, 2, 6, 3.0])
    y = np.asarray([1, 0, 1, 2, 5, 4.0])
    group = np.asarray([1, 2, 2, 3, 4, 4])
    for equal in (True, False):
        scalar = evidence.compare(x, y, group, scale=100, equal=equal, draws=1024)
        v = c.paired(
            dict(a=c.Pair(x, y, scale=100), b=c.Pair(x, x)), group, equal=equal, draws=1024
        )
        for key, value in scalar.items():
            np.testing.assert_allclose(v["a"][key], value, atol=1e-12)
        assert v["b"]["ci95"] == [0, 0] and v["b"]["ties"] == 4


def test_weight_before_nonlinearity_and_stratify():
    group = np.asarray([11, 11, 11, 22])
    x = np.array([0, 0, 0, 9.0])
    y = np.ones_like(x)
    table = dict(a=c.Pair(x, y, root=True))
    f = c.paired(table, group, equal=True, draws=128, strata=group)["a"]
    r = np.sqrt(4.5) - 1
    assert f["difference"] == r and f["ci95"] == [r, r]
    ordinary = c.paired(table, group, draws=256)["a"]
    assert ordinary["difference"] == 0.5
    assert ordinary["ci95"] == [-1.0, 2.0]
    with pytest.raises(ValueError, match="Mixed group"):
        c.paired(table, group, draws=16, strata=np.arange(4))
    with pytest.raises(ValueError, match="Negative"):
        c.paired(dict(q=c.Pair(x, -y, root=True)), group, draws=16)


def test_resampling_whole_recordings_respects_task_balance():
    groups = np.array([0, 0, 1, 2000, 2000])
    base = np.arange(5)
    d = dict(
        row=base,
        cluster=groups,
        step=base,
        exchange=base,
        rotate=base,
        full=np.array([1, 2, 2, 3, 4]),
    )
    alt = dict(d, full=np.zeros(5))
    got = c.microphones(d, alt, draws=128)["episode_cm"]
    assert got["units"] == 3 and got["strata"] == 2 and got["equal"]
    np.testing.assert_allclose(got["difference"], (1.5 + 2 + 3.5) / 3)
    with pytest.raises(ValueError, match="Unmatched"):
        c.microphones(d, dict(alt, row=base[::-1]), draws=16)


def test_phone_unit_is_person_and_accuracy_is_in_points():
    y = np.array([0, 0, 1, 0])
    data = dict(
        participant=np.array([1, 1, 1, 2]),
        cluster=np.arange(4),
        row=np.arange(4),
        label=y,
        model_prediction=y.copy(),
        model_error=np.ones((4, 3)),
    )
    control = dict(data, model_error=np.zeros((4, 3)), model_prediction=np.array([0, 0, 1, 1]))
    result = c.wearable(data, control, draws=256)
    assert result["activity_pp_vs_other"]["difference"] == 50
    assert result["rmse_h8_vs_other"]["difference"] == 1
