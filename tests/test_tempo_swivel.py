import torch

from experiments.tempo.swivel import Correction, Swivel, compose, measure
from fiber.contour.model import FrameJEPA
from fiber.pro.model import initial, local


def example(rows=6):
    torch.manual_seed(721)
    base = FrameJEPA().requires_grad_(False).eval()
    base.initialize_kernel(
        torch.tensor(
            [[[12.0, 0.0], [0.0, 12.0]], [[4.0, 0.0], [0.0, 4.0]], [[0.6, 0.0], [0.0, 0.6]]]
        )
    )
    pose = torch.tensor([111.0, 84.0, 111.0, 110.0, 1.0, 0.0]).repeat(rows, 1)
    poses = initial(pose)
    boxes = torch.tensor([0.0, -10.0, 30.0, 6.0, 0.0, 9.0, 8.0, 15.0]).expand(rows, -1)
    x = torch.cat([poses, boxes], -1)
    a = torch.zeros(rows, 3, 2)
    a[..., 1] = 0.9
    return base, x, a


def test_rotation_about_finger_keeps_the_contact_fixed():
    _, x, _ = example()
    u = torch.zeros(6, 5)
    u[:, 4] = torch.linspace(-0.3, 0.29, 6)
    u[:, 0] = 1.0

    def relative(y):
        return local(y[:, :2] - y[:, 2:4], y[:, 4:6])

    z = compose(x, x[:, 4:6], u, True)
    torch.testing.assert_close(relative(z), relative(x), atol=1e-5, rtol=1e-5)
    direct = compose(x, x[:, 4:6], u, False)
    assert torch.equal(direct[:, 2:4], x[:, 2:4])
    assert not torch.allclose(relative(direct), relative(x))


def test_identity_matches_entire_frozen_forecast_including_history():
    base, x, u = example()
    model = Swivel(base, Correction())
    old, z = base.step(x, u[:, 0])
    feature, _, gate = measure(x, u[:, 0], old, z, *base.parts(x))
    assert feature.shape == (6, 82)
    assert gate.min() > 0
    y, new = model.step(x, u[:, 0])
    assert torch.equal(old, y) and torch.equal(z, new)
    assert torch.equal(model.rollout(x, u), base.rollout(x, u))


def test_contact_refinement_is_row_local_and_preserves_distant_free_motion():
    base, x, a = example()
    layer = Correction()
    model = Swivel(base, layer)
    x[-1, 1] = 30.0
    with torch.no_grad():
        layer.slip[-1].weight.normal_(std=0.03)
        layer.delta.bias.add_(0.04)
    u = a[:, 0].clone().requires_grad_(True)
    y, z = model.step(x, u)
    plain, code = base.step(x, u)
    assert torch.equal(y[-1], plain[-1]) and torch.equal(z[-1], code[-1])
    assert (y[0] - plain[0]).abs().max() > 0
    (y[0, :6].square().sum() + z[0].sum()).backward()
    assert u.grad.isfinite().all() and u.grad[0].abs().max() > 0
    assert torch.count_nonzero(u.grad[1:]) == 0
    assert all(v.grad is None for v in base.parameters())
    assert all(v.grad is not None and v.grad.isfinite().all() for v in layer.parameters())
