"""Properties of the learnable time and inverse-policy inputs."""

import numpy as np
import pytest
import torch

from experiments.tempo.project import solve
from fiber.pro.model import rot
from fiber.tempo.features import axes, commands, coordinates, encode, features
from fiber.tempo.model import Inverse, TimeModel


def observed():
    x = torch.tensor(
        [[142.0, 123.0, 156.0, 104.0, 0.6, 0.8, 0.3, 0.2, -0.8, 0.4, 6.0, 7.0, 1.0, 2.0, 0.3]]
    )
    boxes = torch.tensor([[1.0, -10.0, 20.0, 9.0, -2.0, 12.0, 8.0, 15.0]])
    g = torch.tensor([[10.0, 25.0, 48.0, 82.0, 0.8, -0.6]])
    return x, g, boxes


def test_tempo_coordinates_respect_square_symmetry():
    x, g, boxes = observed()
    z = encode(x, g, boxes)
    axis = torch.tensor([0.0, 1.0])

    def quarter(v):
        w = v.clone()
        for k in range(v.shape[-1] // 2):
            c = 111.5 if k < 2 else 0.0
            w[..., 2 * k : 2 * k + 2] = rot(v[..., 2 * k : 2 * k + 2] - c, axis) + c
        return w

    torch.testing.assert_close(z, encode(quarter(x), quarter(g), boxes))
    g[:, :2] *= 8
    torch.testing.assert_close(z, encode(x, g, boxes))
    # Reflect the board and reverse the local lateral direction of the object.
    for a in (x, g):
        a[..., 0:4:2] = 223.0 - a[..., 0:4:2]
        a[..., 5] *= -1
    x[..., 6:14:2] *= -1
    x[..., 14] *= -1
    boxes[..., ::4] *= -1
    torch.testing.assert_close(z, encode(x, g, boxes))


def test_estimates_broadcast_and_commands_round_trip():
    x, g, boxes = observed()
    z = encode(x[:, None].expand(-1, 4, -1), g[:, None], boxes[:, None])
    assert z.shape == (1, 4, features())
    assert TimeModel(features())(z).shape == (1, 4, 16)
    a = torch.rand(1, 14, 2) * 2 - 1
    orient = axes(x, g)
    torch.testing.assert_close(commands(coordinates(a, *orient), *orient), a)
    y = Inverse(features()).sample(x, g, boxes, torch.randn(1, 5, 28))
    assert y.shape == (1, 5, 14, 2) and torch.isfinite(y).all() and y.abs().max() <= 1


def test_regularized_endpoint_solve():
    torch.manual_seed(230)
    m = torch.randn(2, 5, 3, 9, dtype=torch.float64)
    A = m @ m.transpose(-1, -2) + 0.4 * torch.eye(3)
    b = torch.randn(2, 5, 3, dtype=torch.float64)
    v = solve(A, b)
    torch.testing.assert_close((A @ v[..., None]).squeeze(-1), b, rtol=1e-9, atol=1e-10)


def test_rest_lift_reaches_all_waypoints():
    pytest.importorskip("cv2")
    from experiments.tempo.search import lift

    start = torch.tensor([[[40.0, 43.0]]])
    a = torch.tensor([[[70.0, 52.0]]])
    b = torch.tensor([[[64.0, 82.0]]])
    response = torch.eye(2) / 15.0
    u = lift(start, [a, b], [1.0, 1.0], torch.arange(1.0, 9.0), response)
    p = start[..., None, :] + (u * 15.0).cumsum(-2)
    np.testing.assert_allclose(p[..., 1, :], a, atol=1e-4)
    np.testing.assert_allclose(p[..., -1, :], b, atol=1e-4)
    assert u.abs().max() <= 1


def test_bounded_redistribution_preserves_future_response_with_cross_axis_coupling():
    from fiber.anchor import Fiber
    from fiber.tempo.transport import early, rebalance

    rng = torch.Generator().manual_seed(8671)
    kernel = torch.randn(3, 2, 4, generator=rng)
    fiber = Fiber(kernel.numpy(), 14)
    a = (1.4 * torch.randn(16, 8, 14, 2, generator=rng)).clamp(-1, 1)
    a[0, :, :, 0] = 1
    a[1, :, :, 1] = -1
    candidate = torch.randn(a.shape, generator=rng) * 2
    prev = torch.randn(16, 8, 2, 2, generator=rng)
    prefix = torch.randint(0, 13, (16, 8), generator=rng)
    endpoints = torch.arange(14) >= prefix[..., None] + 1
    tail = torch.arange(14) >= prefix[..., None]
    control = fiber.path(prev, a)
    for b in (early(a, 0.84, prefix), rebalance(a, candidate, prefix)):
        assert torch.isfinite(b).all() and b.abs().max() <= 1
        assert (a - b).abs().max() > 0.5
        torch.testing.assert_close(a.sum(2), b.sum(2), rtol=0, atol=4e-6)
        torch.testing.assert_close(a[tail], b[tail], rtol=0, atol=0)
        torch.testing.assert_close(
            control[endpoints], fiber.path(prev, b)[endpoints], rtol=0, atol=1e-5
        )


def test_retiming_respects_bounds_and_path_sums():
    pytest.importorskip("cv2")
    from experiments.tempo.racing import fast_forward

    u = torch.randn(2, 18, 14, 2, generator=torch.Generator().manual_seed(11)).clamp(-1, 1)
    u[:, 0] = 0
    t = torch.arange(1, 15)
    for v in [0.0, 0.75, 1.0]:
        z = fast_forward(u, t, v)
        assert z.abs().max() <= 1
        torch.testing.assert_close(u.sum(-2), z.sum(-2), rtol=0, atol=5e-6)
        if v == 0.0:
            torch.testing.assert_close(u, z)


def test_timing_can_request_multiple_arrival_times():
    from fiber.tempo.timing import DIM, Timed, timing

    x, g, boxes = observed()
    steps = torch.arange(1.0, 17.0)[None]
    p = timing(x[:, None], g[:, None], steps)
    assert p.shape == (1, 16, DIM)
    assert torch.all(p[:, 1:, 2] < p[:, :-1, 2])
    sample = Timed(features() + DIM, width=32, depth=1).sample_for(
        x, g, boxes, torch.randn(1, 16, 28), steps
    )
    assert sample.shape == (1, 16, 14, 2) and sample.abs().max() <= 1
    assert torch.isfinite(sample).all()


def test_tempo_changes_only_paths_before_the_final_two_commands():
    from fiber.tempo.search import straighten

    v = torch.rand(2, 8, 14, 2) * 2.0 - 1.0
    straight = straighten(v)
    assert straight.shape == v.shape and straight.abs().max() <= 1
    assert torch.equal(straight[:, :, -2:], v[:, :, -2:])
    torch.testing.assert_close(straight.sum(2), v.sum(2), atol=2.0e-6, rtol=0.0)
    torch.testing.assert_close(straight[:, :, :11], straight[:, :, 1:12])


def test_design_averages_four_paired_comparisons_per_factor():
    from experiments.tempo.design import ARMS, CONTRASTS, FACTORS, MARGINAL
    from experiments.tempo.statistics import factorial

    assert len(ARMS) == len(set(ARMS)) == 20
    assert len(CONTRASTS) + len(MARGINAL) == 21
    assert all(u in ARMS and v in ARMS and u != v for u, v in CONTRASTS)
    for factor in range(3):
        scores = {key: np.full((2, 4, 3), bit[factor], dtype=bool) for key, bit in FACTORS.items()}
        for i in range(3):
            np.testing.assert_equal(factorial(scores, i), float(i == factor))


def test_bootstrap_matches_pair_indexing():
    from experiments.tempo.statistics import intervals

    v = np.arange(30).reshape(10, 3) / 11.0
    levels = [0.95, 0.8, 0.7]
    rng = np.random.Generator(np.random.PCG64(174))
    rows = rng.integers(0, 10, size=(3243, 10))
    avg = v[rows].mean(1)
    exact = [np.quantile(avg[:, i], [(1 - q) / 2, (1 + q) / 2]) for i, q in enumerate(levels)]
    np.testing.assert_allclose(
        intervals(v, levels, draws=len(rows), seed=174), exact, atol=6.0e-8, rtol=0.0
    )


def test_holds_cannot_start_after_move_sixteen():
    from experiments.tempo.statistics import grade
    from experiments.transfer.design import BODIES

    body = next(iter(BODIES.values()))
    table = np.zeros((4, 2, 5))
    poses = np.zeros((4, 100, 3))
    poses[:, :, :2] -= body.com
    poses[:, :15, 0] += 21
    poses[1, 15, 0] += 21
    poses[2, 19, 0] += 21
    poses[3, :, 0] += 100
    a, b = grade(table, body, poses[:, :25])
    np.testing.assert_equal(a, [16, 17, 16, -1])
    np.testing.assert_equal(b, [25, -1, -1, -1])
    np.testing.assert_equal(grade(table, body, poses)[1], [25, 26, 30, -1])


def test_tempo_registration_covers_the_runner_and_all_model_families():
    from experiments.tempo.design import LOCK, index
    from experiments.transfer.records import read

    current = index()
    frozen = read(LOCK)
    for k, v in current.items():
        assert frozen[k] == v
    assert frozen["strict_attempts"] == 576000 and frozen["extended_attempts"] == 115200
    assert len(frozen["models"]) == 21
    assert {m["seed"] for m in frozen["models"].values()} == {0, 42, 3072}
    assert all(
        f in frozen["files"]
        for f in (
            "fiber/tempo/recovery.py",
            "fiber/tempo/controller.py",
            "experiments/tempo/run.py",
            "experiments/tempo/registry.py",
        )
    )
