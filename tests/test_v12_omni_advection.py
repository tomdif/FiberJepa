import torch

from experiments.multimodal.omni_v12_advection import Dynamics, move, objective


def test_zero_offset_and_one_cell_translation():
    z = torch.arange(256.0).reshape(1, 256, 1)
    offset = torch.zeros(1, 256, 2)
    torch.testing.assert_close(move(z, offset), z, atol=0.0001, rtol=0)
    offset[:, :, 0] = 1
    moved = move(z, offset).reshape(16, 16)
    torch.testing.assert_close(moved[:, :-1], z.reshape(16, 16)[:, 1:], atol=0.0001, rtol=0)
    torch.testing.assert_close(moved[:, -1], z.reshape(16, 16)[:, -1], atol=0.0001, rtol=0)


def test_dynamics_padding_and_normalization():
    torch.manual_seed(41)
    m = Dynamics()
    z = torch.randn(2, 256, 256)
    u = torch.randn(2, 4, 8, requires_grad=True)
    mask = torch.zeros(2, 8)
    mask[:, :3] = 1
    y = m(z, z * 0, u, mask)
    torch.testing.assert_close(y, m(z, z * 0, u * mask[:, None], mask), rtol=0, atol=0)
    torch.testing.assert_close(y.mean(-1), torch.zeros(2, 256), atol=1.0e-6, rtol=0)
    torch.testing.assert_close(y.square().mean(-1), torch.ones(2, 256), atol=0.00003, rtol=0)
    (y * z).mean().backward()
    assert not u.grad[:, :, 3:].any() and u.grad[:, :, :3].abs().sum() > 0


def test_paired_objective_penalizes_wrong_assignment():
    z = torch.zeros(1, 2, 2, 2)
    y = torch.ones_like(z)
    proper = torch.cat([y, z], 1)
    bad = torch.cat([z, y], 1)
    assert objective("matched", z, y, proper)[0] < objective("matched", z, y, bad)[0]
    assert objective("forecast", z, y, proper)[0] == 0
    assert objective("matched", z, y, proper)[2] == 1
