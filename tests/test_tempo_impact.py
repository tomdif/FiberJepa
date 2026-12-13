import torch

from experiments.tempo.contact_fit import align
from experiments.tempo.impact import (
    POST,
    H,
    Impact,
    Propose,
    decode,
    direct_time,
    free_path,
    pack,
    response,
    unpack,
)
from fiber.pro.model import initial


def fixture():
    torch.manual_seed(413)
    k = torch.arange(H)
    x = torch.randn(H, 15)
    x[:, 4:6] = torch.tensor([1.0, 0.0])
    x[:, :4] *= 20.0
    g = x[:, :6].clone()
    g[:, 4:6] = torch.tensor([0.6, -0.8])
    g[:, 2:4] += torch.randn(H, 2) * 27
    kernel = torch.tensor(
        [
            [[12.94, -0.003], [0.001, 12.94]],
            [[4.9, 0.001], [-0.001, 4.9]],
            [[-0.03, 0.0], [0.0, -0.03]],
        ]
    )
    return x, g, k, kernel


def advance(x, u, k, kernel):
    a = x[:, 6:8]
    b = x[:, 8:10]
    pos = x[:, :2].clone()
    for step, tap in enumerate(u.unbind(1)):
        pos = pos + (tap @ kernel[0] + a @ kernel[1] + b @ kernel[2]) * (step < k[:, None])
        a, b = tap, a
    return pos


def test_actuator_and_bounds():
    x, _, k, kernel = fixture()
    u = torch.rand(H, H, 2) * 2 - 1
    endpoint = advance(x, u, k, kernel)
    carry, jac = response(x, k, kernel)
    assert torch.allclose(
        endpoint, x[:, :2] + carry + (jac * u[..., None]).sum((-3, -2)), atol=3.0e-5
    )
    for straight in (True, False):
        a = free_path(
            x,
            endpoint,
            torch.randn_like(endpoint) * 28,
            torch.randn_like(endpoint),
            k,
            kernel,
            straight=straight,
        )
        assert a.abs().max() <= 1
        assert torch.allclose(advance(x, a, k, kernel), endpoint, atol=6.0e-5)
        distant = free_path(x, endpoint + 900.0, endpoint, endpoint, k, kernel)
        assert torch.isfinite(distant).all() and distant.abs().max() <= 1


def test_contact_clock_and_motion_restore():
    x, g, k, kernel = fixture()
    prior = torch.rand(H, 2)
    anchor = advance(x, torch.rand(H, H, 2), k, kernel)
    post = torch.rand(H, POST, 2) * 2 - 1
    z = pack(x, g, anchor, x[:, :2], prior, k, k + 3, post)
    decoded, _, u, extra, after = unpack(x, g, z)
    assert torch.allclose(anchor, decoded, atol=3e-5)
    assert torch.allclose(u[1:], prior[1:], atol=2e-6)
    assert torch.allclose(extra + direct_time(x, decoded), k.float(), atol=2e-6)
    assert torch.allclose(post, after, atol=2e-6)
    actions = decode(x, g, z, kernel, boost=1.0)
    assert torch.allclose(actions[k, k], post[:, 0], atol=2e-6)


def test_first_movement_ignores_stationary_and_post_goal():
    z = torch.zeros((3, 21, 6))
    z[:, :, 4] = 1.0
    z[0, 4:, 2] = 24.0
    z[1, 17:, 2] = 24.0
    g = z[:, 0].clone()
    g[:, 2] = 24
    mask = torch.ones((3, 20), dtype=torch.bool)
    u = torch.rand(3, 20, 2)
    _, target, eligible, original, k = align(initial(z), g, torch.zeros(3, 8), u, mask, ~mask)
    assert k[0, :4].tolist() == [3, 2, 1, 0]
    assert original[0, 0] and not original[1, 0]
    assert eligible[0].sum() == 4 and not eligible[2].any() and not eligible[1, 0]
    assert torch.allclose(target[0, :4, 8:10], u[0, 3].expand(4, 2))
    assert target[0, :4, 10:].eq(0).all()


def test_batched_actions():
    x, g, k, kernel = fixture()
    proposer = Propose(None, Impact(), kernel)
    for m in [1, 72]:
        a = proposer.sample(x, g, torch.ones(len(k), 8), torch.randn(len(k), m, 2 * H), 2)
        assert a.shape == (len(k), m, H, 2)
        assert a.abs().max() * 1.23 <= 1.000001
