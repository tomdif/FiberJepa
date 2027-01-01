import torch

from experiments.multimodal import omni_v12_speed_bank as method


def test_timing_matched_controls():
    torch.manual_seed(775)
    cmd = torch.randn(32, 4, 4, 8).clamp(-1, 1)
    a = method.bank("tempo", cmd)
    b = method.bank("shuffled", cmd)
    assert a.shape == b.shape == (8, 4, 4, 8)
    assert torch.equal(a.flatten(1, 2).flip(1), b.flatten(1, 2))
    torch.testing.assert_close(
        a.flatten(1, 2).diff(dim=1).square().sum((1, 2)), b.flatten(1, 2).diff(dim=1).square().sum((1, 2))
    )
    assert torch.equal(method.bank("amplitude", cmd)[1], 0.5 * cmd[0])


def test_keeps_all_other_proposals_and_inactive_commands():
    torch.manual_seed(8019)
    samples = torch.randn(16, 8, 4, 8).clamp(-1, 1)
    last = torch.randn(4, 8)
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    noise = torch.randn(4, 2, 8)
    obs = method.base.pool(samples, last, mask, noise)
    rep = method.replace(method.base.pool, samples, last, mask, noise)
    for a, b in zip(obs, rep):
        assert torch.equal(a[:16], b[:16]) and torch.equal(a[24:], b[24:])
        assert torch.count_nonzero(b[..., 3:]) == 0
    truth = method.bank("tempo", torch.cat((obs[0][:, None], obs[1]), 1))
    assert torch.equal(truth, torch.cat((rep[0][:, None], rep[1]), 1)[16:24])
