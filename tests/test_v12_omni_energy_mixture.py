import torch

from experiments.multimodal import omni_v12_energy_mixture as model


def test_calibrated_samples_project_to_masked_mean_and_support():
    torch.manual_seed(4)
    mask = (torch.arange(8)[None] < torch.arange(1, 9)[:, None]).float()
    point = (torch.randn(8, 4, 8) * 0.5).clamp(-1, 1) * mask[:, None]
    width = 0.7 * torch.rand_like(point)
    u = model.bounded_prior(point, width, mask)
    assert torch.isfinite(u).all() and u.abs().max() <= 1.0
    assert not ((1 - mask[:, None, None]) * u).count_nonzero()
    torch.testing.assert_close(u.mean(1), point, rtol=0, atol=1.0e-6)
    q = model.noise(torch.device("cpu")).sort(0).values
    torch.testing.assert_close(q, -q.flip(0))
    torch.testing.assert_close(q, q[:, :1, :1].expand_as(q))


def test_explicit_discrete_energy():
    torch.manual_seed(404)
    mask = (torch.arange(8)[None] < torch.tensor([2, 4, 7])[:, None]).float()
    target, point = torch.randn(2, 3, 4, 8)
    u = torch.randn(3, 8, 4, 8)
    scores = model.scores(point, u, target, mask)
    for n, k in enumerate([2, 4, 7]):
        paths = torch.cat([point[n : n + 1], u[n]])[:, :, :k].flatten(1)
        y = target[n, :, :k].flatten()
        for j, mass in enumerate([1.0, 0.0, 0.5]):
            prob = torch.tensor([mass] + [(1.0 - mass) / 8.0] * 8)
            value = (prob @ (paths - y).norm(dim=1) - 0.5 * prob @ torch.cdist(paths, paths) @ prob) / (
                4 * k
            ) ** 0.5
            torch.testing.assert_close(value, scores[n, j])
