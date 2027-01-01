"""Policy boundary and numerical invariants for the transfer experiments."""

import numpy as np
import pytest
import torch

from experiments.multimodal.omni_v12_droid_grasp_cache import centered
from experiments.multimodal.omni_v12_droid_minimax import bottleneck
from experiments.multimodal.omni_v12_droid_site_context import calibrate
from experiments.multimodal.omni_v12_impulse import Impulse
from experiments.multimodal.omni_v12_inertia import Kinetics, read_map
from experiments.multimodal.omni_v12_landing import coast_factor
from experiments.multimodal.omni_v12_piper_phase import align, anchors
from experiments.multimodal.omni_v12_piper_predict import network, numpy_net
from experiments.multimodal.omni_v12_piper_prospective import feature, pair
from experiments.multimodal.omni_v12_piper_wrist import clock
from experiments.multimodal.omni_v12_shoot import error, limit


def test_rotation_and_translation_equivariance_of_impulse():
    torch.manual_seed(5318)
    m = Impulse().eval()
    m.coeff.copy_(torch.tensor([2.42, 8.9, 8.9, 6.45]))
    z = torch.tensor([[22.0, 16.0, 30.0, 25.0, 0.6, 0.8], [40.0, 25.0, 30.0, 25.0, 0.8, -0.6]])
    last = torch.randn(2, 2) * 0.12
    u = torch.randn(2, 3, 2) * 0.11
    R = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])

    def move(x):
        pair = x.reshape(len(x), 3, 2) @ R
        pair[:, :2] += torch.tensor([81.0, 29.0])
        return pair.flatten(1)

    torch.testing.assert_close(move(m(z, last, u)), m(move(z), last @ R, u @ R), atol=2e-5, rtol=1e-5)


def test_distant_tip_cannot_move_the_block_or_change_its_angle():
    m = Impulse().eval()
    m.coeff.fill_(1)
    z = torch.tensor([[1.0, 1.0, 55.0, 55.0, 0.0, 1.0]])
    a = m(z, torch.ones(1, 2), torch.ones(1, 3, 2))
    torch.testing.assert_close(a[:, 2:], z[:, 2:])
    torch.testing.assert_close(a[:, :2], torch.tensor([[5.0, 5.0]]))
    assert error(a, z).item() == 0.0
    assert (limit(torch.randn(200, 2), 0.5).norm(dim=1) <= 0.500001).all()


def test_rotation_uses_short_way_across_pi():
    a = torch.tensor([[0.0, 0.0, 3.0, 4.0, -1.0, 0.001]])
    b = a.clone()
    b[:, -1] = -0.001
    assert abs(error(a, b).item() - 0.022) < 0.0001


def test_inertial_map_reprojects_normals_and_finite_batch():
    q = torch.zeros(1, 3, 97, 97)
    q[:, 1] = 1.0
    R = torch.tensor([[[0.0, -1.0], [1.0, 0.0]]])
    y = read_map(q, torch.zeros(1, 5, 2), R)
    torch.testing.assert_close(y[0, 0], torch.tensor([0.0, 0.0, 1.0]))
    z = torch.zeros(1, 5)
    result = Kinetics()(z, z, z, z[:, :2], z[:, :2], torch.ones(1), q)
    assert result.shape == z.shape and result.isfinite().all()
    assert coast_factor(8, 0.91) == pytest.approx(sum(0.91**j for j in range(1, 9)))


def test_context_bias_and_no_cross_query_feedback():
    rng = np.random.default_rng(334)
    x = rng.normal(size=(9, 36, 3))
    s = rng.normal(size=(32, 36, 3))
    bias = rng.normal(size=(36, 3))
    for k in ["bias", "ridge"]:
        np.testing.assert_allclose(calibrate(x, s, s + bias, k), x + bias, atol=1e-11)
        p = calibrate(x[:1], s, s + bias, k)
        np.testing.assert_allclose(p, calibrate(x, s, s + bias, k)[:1])
    assert np.allclose(calibrate(x, s, s, "blind"), s.mean(0))


def test_grasp_clock_and_hidden_segment_boundary():
    a = np.zeros((56, 7))
    assert centered(a) is None
    a[17:, -1] = 1.0
    assert centered(a) is None
    a[17, -1] = 0.0
    assert centered(a) == 18
    a[:39, -1] = 0.0
    assert centered(a) is None


def test_frechet_bottleneck_detects_excursion():
    a = torch.zeros(2, 6, 3)
    b = a.clone()
    b[1, 2, 0] = 1.5
    torch.testing.assert_close(bottleneck(a, b), torch.tensor([0.0, 1.5]))
    torch.testing.assert_close(bottleneck(b, a), torch.tensor([0.0, 1.5]))


def test_synchronized_gripping_and_pre_contact_views():
    a = np.zeros((800, 14))
    a[:, 6] = 0.09
    a[344:594, 6] = 0.0
    b = np.copy(a)
    b[:, 6] = 0.09
    b[269:680, 6] = 0.0
    assert clock(a) == (3, 0)
    assert clock(a[:, np.r_[7:14, 0:7]]) == (3, 1)
    out = align([a, b], [0.4, 0.6], True)
    assert len(out) >= len(a)
    i, j, k, l = anchors(out)[1:-1]
    np.testing.assert_allclose(out[j:k, 6], 0.0, atol=1e-8)
    np.testing.assert_allclose(out[[0, -1]], a[[0, -1]])
    assert j - i == 1 and l - k == 1


def test_deployed_predictor_equals_training_network():
    torch.manual_seed(124)
    m = network(29).eval()
    w = {k: v.numpy() for k, v in m.state_dict().items()}
    x = torch.randn(7, 29)
    np.testing.assert_allclose(numpy_net(x.numpy(), w), m(x).detach().numpy(), atol=2e-6)
    y = feature(np.zeros((120, 160, 3), np.uint8))
    assert np.isfinite(y).all()
    v = np.ones((9, 15))
    out = pair(v[0], v, np.ones((9, 3)), np.arange(9), np.ones((9, 4)))
    assert out.shape == (9, 53) and not np.any(out[:, :30])
