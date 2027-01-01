import torch

from experiments.multimodal import omni_v12_chord_net as path
from experiments.multimodal import omni_v12_coverage as data


def test_constant_and_reversed_moments_ignore_unavailable_steps():
    torch.manual_seed(347)
    u = torch.randn(8, 8, 4, 8)
    h = torch.arange(1, 9)
    reverse = torch.zeros_like(u)
    padded = u.clone()
    for i, l in enumerate(h):
        reverse[i, :l] = u[i, :l].flip((0, 1))
        padded[i, l:] = 1234
    a = path.moments(u, h)
    torch.testing.assert_close(
        path.moments(reverse, h),
        a * torch.tensor([1.0, -1.0, 1.0, -1.0])[None, :, None],
        rtol=1e-5,
        atol=1.0e-6,
    )
    torch.testing.assert_close(path.moments(padded, h), a)
    m = path.moments(torch.ones_like(u), h)
    torch.testing.assert_close(
        m[:, :, 0], torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(8, 4), rtol=1e-5, atol=1e-6
    )


def test_randomized_coverage_never_crosses_an_episode_boundary():
    torch.manual_seed(238)
    sizes = torch.tensor([2, 2, 2])
    starts = torch.tensor([0, 2, 4])
    count = torch.tensor([10, 13, 43, 11, 25, 51])
    first = (count + 1).cumsum(0) - (count + 1)
    rgb = torch.arange(sum(count + 1))
    mask = torch.eye(6)
    u = rgb[:, None, None].expand(-1, 4, 8)
    img, prev, fut, chosen, valid, h = data.draw(rgb, u, mask, first, count, starts, sizes, 600)
    i = chosen.argmax(1)
    assert torch.equal(i // 2, torch.arange(3).repeat_interleave(200))
    assert (img[:, 0] >= first[i]).all() and (img[:, -1] <= first[i] + count[i]).all()
    assert (img[:, 1] + h == img[:, -1]).all()
    assert ((valid[:, 0] == 0) | (img[:, 0] + 1 == img[:, 1])).all()
    assert torch.equal(img[:, 0], prev[:, 0, 0])
    expected = img[:, 1:2] + torch.minimum(torch.arange(8)[None], h[:, None] - 1)
    assert torch.equal(expected, fut[:, :, 0, 0])
    assert (fut[:, -1, 0, 0] < first[i] + count[i]).all()


def test_plain_is_identical_to_earlier_prior_and_endpoint_path_uses_no_history():
    torch.manual_seed(784)
    net = path.Model().eval()
    previous = path.prior.Model().eval()
    previous.load_state_dict({k: v for k, v in net.state_dict().items() if not k.startswith("route.")})
    before, now, goal = torch.randn(3, 4, path.D)
    mask = torch.ones(4, 8)
    mask[:, :3] = 0
    last = torch.randn(4, 4, 8)
    valid = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
    x = (before, now, goal, last, mask, valid)
    torch.testing.assert_close(net(*x, "plain"), previous(*x, "innovation"))
    torch.testing.assert_close(net(*x, "muted"), net(*x, "plain"))
    actions = net(*x, "chord")
    assert actions[:, :, :3].abs().max() == 0 and actions.abs().max() <= 1
    assert not torch.equal(actions, net(*x, "plain"))
    assert not net.path(now, goal, mask)[:, :, :3].any()


def test_joint_loss_trainable_and_finite():
    torch.manual_seed(347)
    model = path.Model()
    images = torch.randint(256, (4, 4, 112, 112, 3), dtype=torch.uint8)
    last = torch.rand(4, 4, 8)
    future = torch.rand(4, 8, 4, 8)
    mask = torch.ones(4, 8)
    valid = torch.ones(4, 1)
    loss, parts = path.loss(model, images, last, future, mask, valid, torch.arange(1, 5), 2, "chord")
    assert parts.shape == (8,) and torch.isfinite(parts).all()
    loss.backward()
    for sub in (model.encoder, model.inverse, model.dynamics, model.route, model.prior):
        assert any(v.grad is not None and v.grad.abs().max() > 0 for v in sub.parameters())
