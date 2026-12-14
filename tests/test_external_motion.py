"""Check the held-out recording layout before scoring any model."""

import numpy as np
import pytest

from experiments.multimodal import external_motion as ext


def test_external_coverage_and_clock():
    record = ext.check()
    assert (record["subjects"], record["trials"], record["windows"]) == (24, 360, 1440)
    assert len(record["labels"]) == len(set(ext.ACTIVITY.values())) == 5
    assert ext.ACTIVITY["dws"] == ext.ACTIVITY["ups"]
    for n in (377, 1000, 16424):
        ix = ext.indices(n)
        tick = np.arange(len(ix))
        assert ix[-1] < n and ix[0] == 0
        assert (2 * ix <= 5 * tick).all() and (2 * (ix + 1) > 5 * tick).all()
        assert (ix[8:] - ix[:-8] == 20).all()


def test_external_units_and_causality():
    x = np.zeros((20, 10))
    x[:, 0] = np.arange(20)
    x[:, 1] = -1
    x[:, 5] = 3
    x[:, 7] = 0.25
    obs = ext.convert(x)
    np.testing.assert_allclose(obs[:, 0], 0.75 * 9.80665, rtol=1e-6)
    np.testing.assert_array_equal(obs[:, 4], 3)
    x[8:, 1:] += 50
    np.testing.assert_array_equal(ext.convert(x)[:4], obs[:4])
    x[8:, 0] += 1
    with pytest.raises(ValueError, match="Interrupted"):
        ext.convert(x)


def test_external_weights_people_and_activities_equally():
    y = np.array([0, 1, 2, 2, 2, 3, 4] * 2)
    data = dict(label=y, participant=np.repeat([1, 2], 7))
    z = y == 2
    z[:7] = False
    np.testing.assert_allclose(ext.per_person(data, z), [0, 0.2])
    data.update(model_5=np.where(z, y, 99), hold_error=np.repeat(z[:, None], 3, axis=1))
    scores = ext.score(data)
    assert scores["model_5"] == 0.1
    np.testing.assert_allclose(scores["hold_error"], np.sqrt(0.1))
