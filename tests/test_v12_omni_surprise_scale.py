import numpy as np

from experiments.multimodal import omni_v12_surprise_scale as m


def test_rgb_preserves_exact_sums():
    rng = np.random.default_rng(203)
    x = rng.integers(0, 256, size=(2, 11, 112, 112, 3), dtype=np.uint8)
    x[0, 0] = 255
    a = m.compress(x)
    assert a.shape == (2, 11, 7, 7, 3) and a.dtype == np.uint16
    assert (a[0, 0] == 65280).all()
    np.testing.assert_array_equal(a[1, 3, 2, 4], x[1, 3, 32:48, 64:80].sum((0, 1)))


def test_uses_past_range_and_signed_motion():
    past = np.full((3, 4, 7, 7, 3), 100 * 256, dtype=np.uint16)
    past[2, 0] = 80 * 256
    now = np.full((3, 7, 7, 3), 60 * 256, dtype=np.uint16)
    now[0] = 140 * 256
    np.testing.assert_allclose(m.score(past, now), [5, 5, 20 / 28])
    now.fill(100 * 256)
    assert not m.score(past, now).any()


def test_minor_changes_and_order_irrelevant():
    p = np.zeros((2, 4, 7, 7, 3), np.uint16)
    p[:, 0] = 20 * 256
    y = np.zeros((2, 7, 7, 3), np.uint16)
    y.reshape(2, 49, 3)[0, :24] = 80 * 256
    y.reshape(2, 49, 3)[1, :25] = 80 * 256
    np.testing.assert_allclose(m.score(p, y), [0, 60 / 28])
    np.testing.assert_array_equal(m.score(p, y), m.score(p[:, ::-1], y))
