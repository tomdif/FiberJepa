import torch

from experiments.multimodal.omni_v12_goal_gradient import aim, normalize


def test_padding_and_inactive_channels():
    delta = torch.tensor([[[0.25, 0.0, 0.46], [0.0, 0.0, 5.0]]])
    mask = torch.tensor([[[1.0, 1.0, 0.0]]])
    out = normalize(delta, mask)
    assert out[0, 0, 0] > 1.414 and not out[:, :, 2].any()
    assert not out[:, 1].any()


def test_shift_invariance_and_unrelated_goal():
    class System(torch.nn.Module):
        def forward(self, z, v, u, mask):
            return z + 0.2 + u.mean(1)[:, None] * mask[:, None]

    z = torch.zeros(3, 7, 8)
    target = z.clone()
    target[:, :, 1] = 0.6
    opposite = -target
    mask = torch.zeros(3, 8)
    mask[:, :2] = 1
    out = aim(System(), z, z, target, opposite, 0.2 * mask, mask)
    assert out.shape == (3, 4, 8)
    assert out[:, 0, 1].min() > 1.414 and out[:, 1, 1].max() < -1.414
    assert not out[:, :, 2:].any()
    torch.testing.assert_close(out[:, 0, 0], torch.zeros(3), rtol=0, atol=1.0e-5)
    assert out[:, 3, 0].max() < 0
