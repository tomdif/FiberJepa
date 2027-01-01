import numpy as np
import torch

from experiments.multimodal.omni_v12_reach_policy import decide, paths, pool, predict


def test_smooth_bank_and_mask():
    last = paths(862)[0, 2]
    x = pool(361, last, 5)
    assert x.shape == (32, 4, 4, 8)
    assert np.array_equal(x, pool(361, last, 5)) and not x[:, :, :, 5:].any()
    np.testing.assert_array_equal(x[:14], -x[14:28])
    np.testing.assert_array_equal(x[28, 0, 0, :5], last[-1, :5])
    np.testing.assert_array_equal(x[29, 2, :, :5], last[:, :5])
    assert not x[-1].any() and np.max(abs(x)) <= 1.0


def test_need_four_better_predictions_and_copy_must_win():
    a = torch.ones(4)
    assert decide(a, a - 0.2, a - 0.1)
    assert not decide(a, a - 0.2, a)
    assert not decide(a, torch.tensor([0.01, 0.1, 0.9, 1.01]), a - 0.1)
    assert not decide(a, torch.tensor([0.01, 0.1, 0.9, 1.0]), a - 0.1)


def test_chosen_forecast_controls_decision():
    class Reference:
        def step_twin(self, z, v, u, mask):
            x = torch.zeros_like(z)
            x[:, :, 1] = 2.0
            return x, x

    class Net:
        world = Reference()

    def alt(z, v, u, mask):
        return z + u.mean((1, 2))[:, None, None]

    z = torch.zeros(5, 256, 256)
    bank = torch.zeros(32, 2, 4, 8)
    bank[14] = 0.25
    axes = torch.ones(1, 8)
    choice, info = predict(Net(), alt, z, z[:1] + 0.5, torch.zeros(4, 4, 8), bank, axes)
    assert info["changed"] and choice == 14
    choice, info = predict(Net(), None, z, z[:1] + 0.5, torch.zeros(4, 4, 8), bank, axes)
    assert not info["changed"] and choice == 0
