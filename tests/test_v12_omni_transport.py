import torch

from experiments.multimodal import omni_v12_transport_policy as policy


def test_identical_frames_do_not_invent_motion():
    torch.manual_seed(220)
    z = torch.randn(3, 256, 12)
    q = policy.describe(z, z, z)
    assert q.shape == (3, 192)
    torch.testing.assert_close(q, torch.zeros_like(q), atol=0, rtol=0)
    y = torch.randn_like(z)
    f = policy.field(z, y).reshape(3, 16, 6)
    r = policy.field(y, z).reshape(3, 16, 6)
    torch.testing.assert_close(f, r[:, :, [2, 3, 0, 1, 4, 5]])
    assert f.abs().sum() > 0


def test_soft_match_exposes_horizontal_translation():
    z = torch.eye(256)[None]
    moved = z.reshape(1, 16, 16, 256).roll(1, 2).reshape_as(z)
    features = policy.field(z, moved).reshape(4, 4, 6)
    # Each unit vector moves by one grid cell. The displacement is
    # weighted by energy / (energy + 0.02) before the asinh transform.
    energy = 2.0 / 256.0
    expected = torch.full((4, 2), energy / (energy + 0.02)).asinh()
    torch.testing.assert_close(features[:, 1:3, 1], expected, atol=0.0001, rtol=0)
    torch.testing.assert_close(features[:, 1:3, 3], -expected, atol=0.0001, rtol=0)
    assert features[..., 0].abs().max() < 0.002


def test_control_ignores_only_spatial_fields_and_retains_valid_axes():
    torch.manual_seed(1243)
    u = torch.rand(3, 20, 4, 8)
    u[:, :, :, 5:] = 0
    mask = (u[:, 0, 0] != 0).float()
    one = torch.randn(3, policy.prior.WIDTH)
    img = torch.randn(3, 192)
    x, opts = policy.assemble(one, u, img, "memory")
    y, opts2 = policy.assemble(one, u, img, "transport")
    assert torch.equal(x[:, :-192], y[:, :-192]) and not x[:, -192:].any()
    assert torch.equal(y[:, -192:], img) and torch.equal(opts, opts2)
    assert torch.equal(opts[:, 20], -u[:, 18].flip(1))
    assert torch.equal(opts[:, 21], -u[:, 18, :1].expand(-1, 4, -1))
    model = policy.Innovation()
    pred, w, update = model(y, opts, mask)
    assert not pred[:, :, 5:].any() and pred.abs().max() <= 1 and update.abs().max() <= 0.35
    torch.testing.assert_close(w.sum(-1), torch.ones(3))
    loss = policy.loss(pred, pred.new_zeros(pred.shape))
    loss.backward()
    assert all(torch.isfinite(v.grad).all() for v in model.parameters())
