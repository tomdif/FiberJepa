import torch

from experiments.multimodal import omni_v12_shared_negatives as obj


def test_negatives_preserve_true_pair_source_and_action_frequencies():
    cmd = torch.arange(64).reshape(16, 4, 1, 1).expand(-1, -1, 16, 8)
    truth = cmd[:, :, 0, 0]
    for mode in ["mixed", "shared"]:
        u = obj.assign(cmd, mode)[..., 0, 0]
        assert u.shape == (16, 4, 4)
        assert torch.equal(u.diagonal(dim1=1, dim2=2), truth)
        assert ((u // 16) == (truth[:, :, None] // 16)).all()
        assert (torch.bincount(u.flatten(), minlength=64) == 4).all()
        if mode == "shared":
            assert (u == truth[:, None, :]).all()
        else:
            assert torch.equal((u // 4 % 4).sort(-1).values, torch.arange(4).expand(16, 4, 4))


def test_shared_loss_invariant_to_sibling_order_and_inactive_axes():
    torch.manual_seed(791)
    net = obj.model.Predict().eval()
    x = torch.randint(256, (4, 5, 112, 112, 3), dtype=torch.uint8)
    u = torch.randn(4, 4, 16, 8)
    m = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]).expand(4, 8)
    loss, _ = obj.loss(net, x[:, 0], x[:, 1:], u, m, "shared")
    order = torch.tensor([3, 1, 0, 2])
    with torch.no_grad():
        other, _ = obj.loss(
            net, x[:, 0], x[:, 1:][:, order], u[:, order] + 81 * (1 - m[:, None, None]), m, "shared"
        )
    torch.testing.assert_close(loss, other, rtol=1.0e-5, atol=1.0e-5)
    loss.backward()
    for p in net.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_counterfactual_flat_motion_has_no_identification_credit_in_loss():
    torch.manual_seed(901)
    net = obj.model.Predict().eval()
    x = torch.randint(256, (4, 112, 112, 3), dtype=torch.uint8)
    u = torch.zeros(4, 4, 16, 8)
    g = torch.flip(x, [1])[:, None].expand(-1, 4, -1, -1, -1)
    with torch.no_grad():
        for mode in ["shared", "mixed"]:
            loss, stats = obj.loss(net, x, g, u, torch.ones(4, 8), mode)
            torch.testing.assert_close(stats[0], torch.tensor(4.0).log())
            torch.testing.assert_close(stats[2], torch.tensor(0.25))
            assert torch.isfinite(loss)
