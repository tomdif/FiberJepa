import pytest
import torch

from experiments.multimodal import omni_v12_clock_policy as direct
from experiments.multimodal import omni_v12_span as span


def test_time_intervention_and_replacement():
    z = torch.ones(1, 2)
    assert torch.equal(span.deadlines("spans", 5, z), torch.arange(1, 9) / 8)
    assert torch.equal(span.deadlines("fixed", 5, z), torch.full((8,), 5 / 8))
    with pytest.raises(ValueError):
        span.deadlines("bad", 1, z)
    x = torch.randn(32, 4, 8)
    y = torch.randn(32, 3, 4, 8)
    samples = torch.randn(8, 8, 4, 8)
    a, b = span.replace_blocks(x, y, samples)
    for new, old in [(a, x), (b, y)]:
        assert torch.equal(new[:16], old[:16]) and torch.equal(new[24:], old[24:])
    assert torch.equal(torch.cat([a[16:24, None], b[16:24]], 1), samples[:, :4])


class Frozen:
    def encode_context(self, z, g, velocity, mask, time, last):
        self.observed = z, g, velocity, mask, time, last
        return time[:, None]

    def sample(self, ctx, mask, k, steps):
        assert steps == 8 and k == 2
        return ctx[..., None, None, None].expand(len(ctx), 2, 8, 4, 8)


def test_library_queries_current_or_goal_only_and_masks_actions():
    actor = Frozen()
    z = torch.randn(2, 16, 4)
    target = z + 1
    last = torch.rand(2, 4, 8)
    axes = torch.arange(8)[None] < torch.tensor([[2], [5]])
    options = direct.library(actor, z, target, z * 0, last, axes)
    assert options.shape == (2, 20, 4, 8)
    assert torch.equal(actor.observed[1].reshape(2, 9, 16, 4)[:, -1], z)
    for k in range(8):
        assert torch.equal(actor.observed[1].reshape(2, 9, 16, 4)[:, k], target)
        assert torch.all(options[:, 2 * k : 2 * k + 2, :, 0] == (k + 1) / 8)
    assert not options[:, -1].any()
    assert torch.equal(options[:, -2], -last.flip(1) * axes[:, None])
    assert not (options * ~axes[:, None, None]).any()


def test_command_summary_and_mixing_are_basis_equivariant():
    torch.manual_seed(4211)
    q = torch.linalg.qr(torch.randn(8, 8)).Q
    n = 3
    x = torch.randn(n, 256, 256)
    delta = x * 0.01
    g = x + torch.randn_like(x)
    bank = torch.randn(n, 20, 4, 8) * 0.10
    last = torch.randn(n, 4, 8) * 0.2
    a = direct.summary(x, g, delta, bank, last)
    b = direct.summary(x, g, delta, bank @ q, last @ q)
    assert a.shape == (n, direct.WIDTH)
    torch.testing.assert_close(a, b, atol=1.0e-5, rtol=1.0e-5)
    choose = direct.Chooser()
    torch.testing.assert_close(
        direct.mix(choose(a), bank) @ q, direct.mix(choose(b), bank @ q), atol=1.0e-5, rtol=1.0e-5
    )


def test_teacher_terms_do_not_affect_imitation_baseline():
    logits = torch.randn(4, 20, requires_grad=True)
    u = torch.rand(4, 20, 4, 8)
    y = torch.rand(4, 4, 8)
    errors = torch.rand(4, 20)
    first = direct.loss(logits, u, y, errors, "recorded")
    second = direct.loss(logits, u, y, errors.flip(1), "recorded")
    assert torch.equal(first, second)
    effect = direct.loss(logits, u, y, errors, "predicted")
    torch.testing.assert_close(effect, direct.loss(logits, u, y, errors + 2.0, "predicted"))
    assert effect > first
    effect.backward()
    assert logits.grad.isfinite().all()
    with pytest.raises(ValueError):
        direct.loss(logits, u, y, errors, "unknown")
