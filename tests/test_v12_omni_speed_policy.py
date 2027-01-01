import torch

from experiments.multimodal import omni_v12_speed_policy as policy


def test_prefix_ignores_speed_changes_even_at_zero_cost():
    for i in range(7):
        for kind in ("reserve", "dominant"):
            assert not policy.choose(kind, 4 * i, 1, torch.zeros(8), torch.ones(8, dtype=torch.bool))[1]
    assert policy.choose("reserve", 28, 1, torch.zeros(8), torch.zeros(8, dtype=torch.bool))[1]
    assert policy.choose("tempo", 0, 1, torch.zeros(8), torch.zeros(8, dtype=torch.bool))[1]


def test_dominant_must_have_all_horizons():
    z = torch.ones(1, 256, 3)
    g = torch.zeros_like(z)
    original = torch.ones(4, 256, 3)
    extra = torch.zeros(8, 4, 256, 3)
    extra[:3, 1] = 1.2
    good = policy.dominance(z, g, original, extra)
    assert good.shape == (8,) and good.tolist() == [False] * 3 + [True] * 5
    assert policy.choose("dominant", 28, 4, torch.arange(8).float(), good) == (3, True)
    assert policy.choose("dominant", 28, 3, torch.arange(8).float(), good) == (3, False)
    assert not policy.choose("dominant", 40, 4, torch.zeros(8), torch.zeros_like(good))[1]
