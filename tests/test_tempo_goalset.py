import pytest
import torch

from experiments.tempo.goalset import TRIALS, Region, aim, nearest
from fiber.pro.search import error


def test_nearest_disk_point_minimizes_axis_bounded_travel():
    delta = torch.tensor(
        [[0.0, 0.0], [2.0, -1.0], [20.0, -20.0], [2.0, 32.0], [-15.0, 14.0], [9.0, 12.0]],
        dtype=torch.float64,
    )
    result = nearest(delta, 8.0)
    assert result[:2].count_nonzero() == 0
    torch.testing.assert_close(result[3], delta.new_tensor([2.0, 24.0]))
    torch.testing.assert_close(
        result[2:].sub(delta[2:]).norm(dim=-1), torch.full((4,), 8.0, dtype=delta.dtype)
    )
    limit = result[2:].abs().amax(-1, keepdim=True)
    residual = (delta[2:].abs() - (limit - 0.001)).clamp_min(0)
    assert (residual.norm(dim=-1) > 8).all()


def test_near_target_stays_inside_conservative_visual_limits():
    x = torch.zeros(100, 15)
    x[:, 2:4] = torch.arange(100)[:, None]
    x[:, 4] = 1
    g = torch.zeros(100, 6)
    g[:, 2:4] = 35.0
    g[:, 5] = -1
    goal = g.clone()
    proposal = aim(x, g, torch.arange(100)[:, None], "near")
    d, a = error(proposal, g)
    assert (d < 8.25).all() and (a < 0.33).all()
    assert torch.equal(goal, g)
    assert torch.equal(nearest(x[:, 2:4]).flip(-1), nearest(x[:, 2:4].flip(-1)))


@pytest.mark.parametrize("tag", TRIALS)
def test_regions_use_each_noise_sample_once_and_keep_branch_order(tag):
    class Base:
        total = 0

        def sample(self, x, g, boxes, noise, n):
            self.total += noise.numel() // 28
            assert len(x) == len(g) == len(boxes) == len(noise)
            return noise.unflatten(-1, (14, 2))

    model = Base()
    trial = Region(model, tag)
    for b, m in [(2, 72), (144, 1)]:
        x, g, boxes = torch.randn(b, 15), torch.randn(b, 6), torch.rand(b, 8)
        z = torch.randn(b, m, 28)
        output = trial.sample(x, g, boxes, z)
        assert torch.equal(output.flatten(-2), z)
    assert model.total == 288
