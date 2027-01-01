import torch

from experiments.multimodal import omni_v12_aligned_full as a


def test_matches_interpolated_phase_controls():
    start = torch.zeros(1, 2, 3)
    measured = start + 3
    steps = torch.tensor([[4.0, 8.0], [2.0, 4.0], [12.0, 24.0]])[:, :, None, None] * torch.ones(2, 3)
    err = a.errors(start, measured, steps, 4)
    assert err.shape == (3, 9)
    assert err.argmin(-1).tolist() == [3, 6, 1]
    u = torch.arange(3 * 2 * 4 * 8).reshape(3, 2, 4, 8)
    for kind, target in [("aligned", [3, 6, 1]), ("reflected", [5, 2, 7])]:
        t, choice = a.propose(u, err, 4, 5, kind)
        assert choice.tolist() == target
        for i, pos in enumerate(target):
            flat = u[i].reshape(-1, 8)
            expected = torch.stack([flat[min(pos + j, len(flat) - 1)] for j in range(20)])
            assert torch.equal(t[i].reshape(-1, 8), expected)


def test_static_scene_preserves_elapsed_time():
    x = torch.zeros(1, 2, 4)
    u = torch.randn(24, 4, 4, 8)
    for n in (1, 2, 4):
        err = a.errors(x, x, torch.zeros(24, 2, 2, 4), n)
        for kind in a.VARIANTS[1:]:
            t, c = a.propose(u, err, n, 2, kind)
            assert (c == n).all()
            assert torch.equal(t.flatten(1, 2), u.flatten(1, 2)[:, n : n + 8])


def test_new_suffixes_cannot_change_mask():
    u = torch.randn(24, 6, 4, 8)
    u[:, :, :, 3:] = 0
    for n in (1, 2, 4):
        d = torch.rand(24, 2 * n + 1)
        for kind in a.VARIANTS[1:]:
            t, c = a.propose(u, d, n, 8, kind)
            assert not t[:, :, :, 3:].any()
            assert (c >= 0).all() and (c <= 2 * n).all()
