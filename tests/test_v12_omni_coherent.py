import torch

from experiments.multimodal.omni_v12_coherent import sample


def test_shuffled_changes_only_timing():
    rng = torch.Generator().manual_seed(32618)
    e = 0.2 * torch.randn(24, 6, 4, 8, generator=rng)
    e[:, :, :, 5:] = 0
    weights = torch.randn(24, generator=rng).softmax(0)
    noise = torch.randn(64, 24, generator=rng)
    a = sample(e, weights, noise, False).flatten(1, 2)
    b = sample(e, weights, noise, True).flatten(1, 2)
    assert a.abs().max() <= 1 and not a[:, :, 5:].any()
    for t in range(a.shape[1]):
        torch.testing.assert_close(a[:, t].roll(-13 * t, 0), b[:, t], atol=0, rtol=0)
    assert not torch.equal(a, b)
    assert torch.equal(a[:, 0], b[:, 0])


def test_no_new_directions_when_one_elite_dominates():
    e = torch.rand(24, 4, 4, 8)
    weights = torch.zeros(24)
    weights[3] = 1.0
    noise = torch.randn(64, 24)
    for control in [True, False]:
        torch.testing.assert_close(sample(e, weights, noise, control), e[3].expand(64, -1, -1, -1))
