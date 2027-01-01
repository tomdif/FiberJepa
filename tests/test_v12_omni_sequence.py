import numpy as np
import torch

from experiments.multimodal.omni_v12_sequence_eval import make_actions, options, prefix, rollout


def test_foils_are_distinct_and_same_offset():
    menu = options(12)
    assert np.array_equal(menu, options(12))
    assert np.array_equal(menu[:, 0], np.arange(12))
    assert all(len(set(row)) == 6 for row in menu)
    u = torch.randn(12, 10, 4, 8)
    o = make_actions(u, torch.tensor(menu))
    assert o.shape == (12, 10, 6, 4, 8)
    torch.testing.assert_close(o[:, :6], u[menu, 4:])
    torch.testing.assert_close(o[:, 6], -u[:, 4:])
    torch.testing.assert_close(o[:, 7], u[:, 3:4].expand(-1, 6, -1, -1))
    torch.testing.assert_close(o[:, 8], u[:, 3:4, -1:].expand(-1, 6, 4, -1))
    torch.testing.assert_close(o[:, 9], u[:, 4:].flip(1))


def test_autoregression_uses_only_history_and_own_velocity():
    x = torch.zeros(1, 5, 256, 256)
    x[:, -1] = 1.0
    u = torch.zeros(1, 2, 6, 4, 8)
    u[:, 1, 2] = 1.0
    axes = torch.ones(1, 8)

    def step(z, v, cmd, mask):
        return z + v + cmd[:, 0, :1, None]

    out = rollout(None, step, x, u, axes)
    torch.testing.assert_close(out[0, 0, :, 0, 0], torch.tensor([2.0, 3.0, 4.0, 5.0, 6.0, 7.0]))
    torch.testing.assert_close(out[0, 1, :, 0, 0], torch.tensor([2.0, 3.0, 5.0, 7.0, 9.0, 11.0]))
    expected = prefix(None, step, x, u[:, 1], axes)
    torch.testing.assert_close(expected, torch.tensor([[0.0, 0.0, 1.0, 1.0]]))
    u[:, :, 4:] = -100.0
    torch.testing.assert_close(prefix(None, step, x, u[:, 1], axes), expected)
