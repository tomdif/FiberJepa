import torch

from experiments.multimodal import omni_v12_motion_latent as method


def test_strict_candidate_grouping():
    u = torch.arange(12.0).reshape(12, 1, 1).expand(12, 16, 8)
    bank = method.candidate_groups(u, 4)
    assert bank.shape == (12, 4, 16, 8)
    assert torch.equal(bank[torch.arange(12), torch.arange(12) % 4], u)
    assert torch.equal(bank[8, 0], u[8])
    assert torch.equal(bank[11, 3], u[11])


def test_static_feature_and_command_mask():
    torch.manual_seed(7)
    z = torch.randn(4, 192)
    g = torch.randn(4, 192)
    assert torch.equal(method.observed(z, g, "change"), -method.observed(g, z, "change"))
    assert not method.observed(z, z, "change").count_nonzero()
    model = method.Predict()
    u = torch.randn(4, 3, 16, 8)
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]).repeat(4, 1)
    pred = model.forecast(z, u, mask)
    u[:, :, :, 2:] = 1000
    torch.testing.assert_close(pred, model.forecast(z, u, mask), rtol=0, atol=0)
    torch.testing.assert_close(pred.norm(dim=-1), torch.ones(4, 3))
    torch.testing.assert_close(model.forecast(z, u.flip(1), mask), pred.flip(1))


def test_contrastive_gradient_finite():
    torch.manual_seed(33)
    model = method.Predict()
    x = torch.randint(0, 256, (4, 2, 112, 112, 3), dtype=torch.uint8)
    u = torch.randn(4, 16, 8)
    for kind in method.MODES:
        model.zero_grad(set_to_none=True)
        loss, m = method.loss(model, x, u, torch.ones(4, 8), kind, 2)
        assert torch.isfinite(m).all()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
