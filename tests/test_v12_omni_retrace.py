import numpy as np
import pytest

pytest.importorskip("gymnasium")
from experiments.multimodal import omni_v12_recent_policy as prior
from experiments.multimodal import omni_v12_retrace as retrace


def test_only_last_block_used_once_and_inactive_axes_zeroed():
    for d in (1, 2, 5, 8):
        v = np.random.default_rng(d).uniform(-1, 1, (5, d)).astype(np.float32)
        x = prior.request(v, "past")
        np.testing.assert_array_equal(x[0, :, :d], v[1:])
        assert not x[:, :, d:].any() and not prior.request(v, "empty").any()
        np.testing.assert_array_equal(prior.request(v, "opposite"), -x)
        v[0].fill(8.0)
        np.testing.assert_array_equal(prior.request(v, "past"), x)
        with pytest.raises(AssertionError):
            prior.request(v[1:], "past")


def test_exact_negated_primitive_retrace_and_rest_controls():
    for d in (1, 2, 5, 8):
        path = np.random.default_rng(d).uniform(-1, 1, (8, d)).astype(np.float32)
        u = retrace.design(path).reshape(5, 24, 8)
        assert not u[0].any() and not u[:, :, d:].any()
        assert not u[:, 16:].any() and not u[[1, 3], 8:].any()
        for i in [1, 2]:
            np.testing.assert_array_equal(u[i, :8, :d], path)
            np.testing.assert_array_equal(u[i + 2], -u[i])
        np.testing.assert_array_equal(u[2, 8:16, :d], -path[::-1])
        assert not u[[2, 4]].astype(np.float64).sum(1).any()


def test_common_history_and_outbound_required_for_both_polarities():
    x = np.zeros((5, 6, 112, 112, 3), np.uint8)
    x[1:3, :2] = 50
    x[3:5, :2] = 90
    x[:, 2:] = np.arange(5, dtype=np.uint8).reshape(5, 1, 1, 1, 1)
    assert retrace.paired(x)
    for k in [1, 2, 3, 4]:
        y = x.copy()
        y[k, 1, -1, -1, -1] += 1
        assert not retrace.paired(y)


def test_clipped_bank_and_matching_tapes_for_retrace():
    bank = np.random.default_rng(5).uniform(-1, 1, (11, 10, 4, 3)).astype(np.float32)
    for i in range(31):
        idx, t, r = retrace.draw(i, bank)
        np.testing.assert_array_equal(r[1, :2, :, :3], bank[idx[0], t[0] : t[0] + 2])
        assert np.array_equal(retrace.draw(i, bank)[2], r)
    with pytest.raises(AssertionError):
        retrace.design(np.full((8, 1), 1.1))
