import numpy as np

from experiments.multimodal import omni_v12_order_memory as model


def test_order_features_change_sign_and_capture_closing_loops():
    rng = np.random.default_rng(345)
    u = rng.normal(size=(7, 5, 16, 8))
    np.testing.assert_allclose(model.signature(u), -model.signature(u[:, :, ::-1]), atol=1e-12)
    u[:, :, 8:] = u[:, :, :8][:, :, ::-1]
    np.testing.assert_allclose(model.signature(u), 0, atol=1.0e-8)
    # Counterclockwise closed square. Its signed area survives zero mean.
    a = np.zeros((1, 1, 16, 8))
    a[0, 0, ::4, :2] = [[1, 0], [0, 1], [-1, 0], [0, -1]]
    assert model.signature(a)[0, 0, 8] > 0.5 and not a.sum(2).any()


def test_memory_forecast_has_no_goal_or_batch_dependence():
    rng = np.random.default_rng(38)
    x = rng.integers(0, 256, (6, 8, 8, 3), dtype=np.uint8)
    u = rng.normal(size=(6, 4, 16, 8)).astype(np.float32)
    u[:, 1::2] = u[:, ::2, ::-1]
    y = rng.normal(size=(6, 4, 15))
    b = np.zeros_like(y)
    for area in [False, True]:
        mem = model.Memory(x, u, y, b, area=area)
        a, c = mem.predict(x, u, b)
        np.testing.assert_allclose(a[:, ::2], -a[:, 1::2], atol=1e-9)
        assert not np.allclose(c, a)
        q = mem.predict(x[4:5], u[4:5, 3:], b[4:5, 3:])[0]
        np.testing.assert_allclose(q, a[4:5, 3:], atol=1e-10)
        idx = [2, 3, 0, 1]
        np.testing.assert_allclose(mem.predict(x, u[:, idx], b)[0], a[:, idx], atol=1e-10)
        reordered = model.Memory(x[::-1], u[::-1], y[::-1], b, area=area)
        np.testing.assert_allclose(reordered.predict(x, u, b)[0], a, atol=1e-10)


def test_zero_residual_retains_baseline():
    rng = np.random.default_rng(251)
    x = rng.integers(0, 256, (2, 8, 8, 3), dtype=np.uint8)
    u = rng.normal(size=(2, 4, 16, 8))
    u[:, 1::2] = u[:, ::2, ::-1]
    prior = rng.normal(size=(2, 4, 2))
    mem = model.Memory(x, u, prior, prior)
    assert np.array_equal(mem.predict(x, u, prior)[0], prior)
