import numpy as np

from experiments.shared.silhouette_data import STEPS, Body, batch


def test_varied_practice_is_independent_and_bounded():
    a = batch(0, 64)
    same = batch(0, 64)
    other = batch(1, 64)
    smoke = batch(0, 64, probe=True)
    for key, v in a.items():
        assert np.array_equal(v, same[key])
        assert not np.array_equal(v, other[key])
        assert not np.array_equal(v, smoke[key])
        assert np.isfinite(v).all()
    assert a["commands"].shape == (64, STEPS, 2)
    assert np.abs(a["commands"]).max() <= 1
    for row, xy in zip(a["parameters"], a["initial"], strict=True):
        b = Body(*row)
        shape = b.vertices
        assert np.isclose(shape[0, :, 1].max(), shape[1, :, 1].min())
        assert shape[0, :, 0].min() - 1e-7 <= shape[1, :, 0].min()
        assert shape[1, :, 0].max() <= shape[0, :, 0].max() + 1e-7
        np.testing.assert_allclose(shape.mean((0, 1)), b.center, atol=1e-9)
        radius = np.linalg.norm(shape - b.center, axis=-1).max()
        assert 30 <= radius <= 94
        assert np.all((xy[:2] >= 4) & (xy[:2] <= 508))
        c, s = np.cos(xy[4]), np.sin(xy[4])
        center = xy[2:4] + np.array([[c, -s], [s, c]]) @ b.center
        assert np.linalg.norm(xy[:2] - center) > radius + 22


def test_generator_has_mirrored_and_centered_stems():
    x = batch(3, 256)["parameters"]
    where = 2 * x[:, 4] / (x[:, 0] - x[:, 2])
    assert np.all(np.abs(where) <= 1.00000001)
    assert all(np.isclose(where, z).any() for z in [-1.0, 0.0, 1.0])
    assert (np.abs(where) < 0.85).sum() >= 64
    assert (np.abs(where) > 0.1).sum() >= 64
