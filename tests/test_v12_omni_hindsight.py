import torch

from experiments.multimodal import omni_v12_hindsight_direct as calibration
from experiments.multimodal import omni_v12_hindsight_recorded as evaluation


def test_identity_with_short_or_uninformative_history():
    torch.manual_seed(11)
    x = torch.randn(3, 2, 4, 8)
    cmd = torch.randn(3, 4, 8).clamp(-1, 1)
    for effect, target in ((x, 3 * x), (x * 0, x), (x.repeat(1, 4, 1, 1), x.repeat(1, 4, 1, 1))):
        scale, _ = calibration.factor(effect, target, False)
        assert torch.equal(torch.ones_like(scale), scale)
        neutral = torch.rand_like(cmd)
        assert torch.equal(cmd, calibration.correct(cmd, neutral, scale))


def test_calibration_uses_corresponding_commands_and_per_episode_statistics():
    x = torch.eye(4)[:, :, None].expand(-1, -1, 8).unsqueeze(0).repeat(2, 1, 1, 1)
    target = x.clone()
    target[0] *= 2
    target[1] *= 0.25
    gain, stats = calibration.factor(x, target, False)
    torch.testing.assert_close(gain, torch.tensor([1.8, 1 - 0.75 / (1 + 0.05 * (1 + 0.25**2))]))
    assert (stats[:, 2] < 0.85 * stats[:, 1]).all()
    shifted, _ = calibration.factor(x, target, True)
    # The orthogonal placebo has zero inner product. It can still
    # pass the error test by shrinking the irrelevant signal.
    expected = 1 - 1 / (1 + 0.05 * (1 + torch.tensor([2.0, 0.25]).square()) + 1e-6 / 32)
    torch.testing.assert_close(shifted, expected)
    assert (shifted < gain).all()
    torch.testing.assert_close(gain[:1], calibration.factor(x[:1], target[:1], False)[0])


def test_residual_is_relative_to_stay_command_and_respects_limits():
    neutral = torch.linspace(-1.0, 1.0, 32).reshape(1, 4, 8).repeat(3, 1, 1)
    base = neutral.flip(-1)
    answer = calibration.correct(base, neutral, torch.tensor([0.0, 1.0, 3.0]))
    torch.testing.assert_close(answer[0], neutral[0])
    torch.testing.assert_close(answer[1], base[1])
    torch.testing.assert_close(answer[2], (3 * base[2] - 2 * neutral[2]).clamp(-1, 1))
    assert answer.abs().max() == 1


def test_only_goal_changes_when_replacing_requested_image(monkeypatch):
    import numpy as np

    torch.manual_seed(7342)
    batch = 2
    x = torch.randint(256, (batch, 6, 112, 112, 3), dtype=torch.uint8).numpy()
    net = calibration.policy.Model().eval()
    past = torch.rand(batch, 4, 4, 8)
    mask = torch.ones(batch, 8)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda x: x)

    def act():
        with torch.no_grad():
            return evaluation.directions(net, x, np.zeros_like(x[:, 0]), past, mask)

    a = act()
    x[:, -1] = 255
    b = act()
    assert not torch.equal(a["chord"], b["chord"])
    for name in [
        "neutral",
        "achieved",
        "calibrated_stats",
        "shifted_stats",
        "wrong",
        "calibrated_wrong",
        "shifted_wrong",
    ]:
        torch.testing.assert_close(a[name], b[name])
