import numpy as np

from experiments.multimodal import omni_v12_even_memory as parts
from experiments.multimodal import omni_v12_symmetric_memory as model


def test_reversal_invariance_and_correction():
    rng = np.random.default_rng(218)
    x = rng.integers(0, 256, (35, 8, 8, 3), dtype=np.uint8)
    u = rng.uniform(-1, 1, (35, 4, 16, 8))
    u[:, 1::2] = u[:, ::2, ::-1]
    t = rng.normal(size=(35, 4, 12))
    f = rng.normal(size=t.shape)
    assert np.array_equal(parts.even(u[:, ::2]), parts.even(u[:, 1::2]))
    predictor = model.Adapt(x[:30], u[:30], t[:30], f[:30])
    p, w = predictor.plan(x[30:], u[30:])
    q, w0 = predictor.plan(x[30:31], u[30:31, 1:2])
    np.testing.assert_allclose(q, p[:1, 1:2], atol=1e-10)
    np.testing.assert_allclose(w0, w[:1], atol=1.0e-10)
    assert w.min() >= 0 and w.max() <= 1
    reverse = f[30:, [1, 0, 3, 2]]
    delta = model.correction(f[30:], reverse, p, t[30:])
    np.testing.assert_allclose(delta[:, :, ::2], delta[:, :, 1::2], atol=1e-10)
    target = t[30:] @ f[30:].swapaxes(-1, -2)
    out = target + delta
    np.testing.assert_allclose(
        out[:, :, ::2] - out[:, :, 1::2], target[:, :, ::2] - target[:, :, 1::2], atol=1e-10
    )
    np.testing.assert_allclose(
        0.5 * parts.scores(p, t[30:]), 0.5 * (out + out[:, :, [1, 0, 3, 2]]), atol=1.0e-10
    )


def test_uncertain_adaptation_abstains():
    x = np.zeros((100, 8, 8, 3), np.uint8)
    for imp in [-np.ones(100), np.zeros(100), np.tile([-1.0, 1.0], 50)]:
        assert np.all(model.trust(x, imp, x[:2]) == 0.0)
    assert np.all(model.trust(x, np.ones(100), x[:3]) == 1.0)
