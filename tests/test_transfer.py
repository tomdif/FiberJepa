"""Protocol invariants for the shape and camera study. Runs on CPU without Warp."""

import math

import numpy as np
import pytest
import torch

from experiments.pro_policy import Smooth, Static
from experiments.transfer.design import (
    BODIES,
    BUDGET,
    CAMERAS,
    DEV_RNG,
    METHODS,
    STEPS,
    N,
    attainment,
    sample,
    validate,
)
from experiments.transfer.planners import Proposals, flatten_prefix
from fiber.anchor import operators
from fiber.pro.model import SurfaceJEPA, initial
from fiber.pro.search import ArcSearch


def test_equal_area_and_original_inertia():
    for body in BODIES.values():
        assert body.area.sum() == 6300
        assert body.inertia > 0
        bar, stem = body.boxes
        assert bar[1] + bar[3] == stem[1] - stem[3]
        assert abs(body.offset) < bar[2] + stem[2]
    assert len({round(b.inertia) for b in BODIES.values()}) == 4
    np.testing.assert_allclose(BODIES["tee"].com, [0.0, 40.714285714285715])
    assert BODIES["tee"].inertia == pytest.approx(1931.6326530612246)


def test_all_cameras_keep_board_inside_image():
    corners = np.array([[0.0, 0.0], [511.0, 0.0], [0.0, 511.0], [511.0, 511.0]])
    for name, camera in CAMERAS.items():
        px = camera.project(corners)
        if name == "original":
            np.testing.assert_array_equal(px, corners)
        else:
            assert np.min(px) > 0 and np.max(px) < 511
            assert np.linalg.norm(px - corners, axis=-1).min() > 10
            # A true perspective projection has depth varying across the board.
            assert np.linalg.norm(camera.projection()[2, :2]) > 1e-5


def test_tasks_are_matched_and_valid():
    x = sample()
    assert x.shape == (N, 2, 5)
    assert len(np.unique(x.reshape(-1, 5), axis=0)) == N * 2
    assert not np.array_equal(x, sample(seed=DEV_RNG))
    np.testing.assert_array_equal(x, sample())
    x[0, 0, 0] = 0
    with pytest.raises(ValueError, match="wall"):
        validate(x)


def test_hold_counter_requires_consecutive_steps():
    distance = np.full((4, STEPS), 21.0)
    angle = np.full_like(distance, math.radians(20))
    distance[0, :10] = 20.0
    distance[1, -10:] = 20.0
    distance[2, 1:10] = 0.0
    distance[2, 11:20] = 0.0
    distance[3, -9:] = 0.0
    entry, solved = attainment(distance, angle)
    np.testing.assert_array_equal(entry, [1, 16, 2, 17])
    np.testing.assert_array_equal(solved, [10, 25, -1, -1])
    distance[0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        attainment(distance, angle)


def dummy():
    model = SurfaceJEPA()
    model.initialize_kernel([[[13, 0.1], [0, 13]], [[5, 0], [0.2, 5]], [[0.04, 0.09], [0, -0.04]]])
    x = initial(
        torch.tensor([[24.0, 110.0, 100.0, 98.0, 1.0, 0.0], [71.0, 12.0, 126.0, 99.0, 0.0, 1.0]])
    )
    x[:, 6:10] = torch.randn(2, 4)
    g = torch.tensor(
        [[170.0, 165.0, 174.0, 156.0, 0.0, 1.0], [155.0, 170.0, 99.0, 147.0, 1.0, 0.0]]
    )
    return model, x, g


def test_chord_is_bounded_and_on_the_same_fiber():
    model, _, _ = dummy()
    op = operators(model.kernel[:3].numpy(), 14)[1]
    a = torch.rand((3, 144, 14, 2)) * 2 - 1
    b = flatten_prefix(a)
    assert b.shape == a.shape and b.abs().max() <= 1
    np.testing.assert_allclose(
        a.flatten(-2).numpy() @ op, b.flatten(-2).numpy() @ op, rtol=0, atol=3e-5
    )
    torch.testing.assert_close(a[:, :, -2:], b[:, :, -2:])
    assert not torch.equal(a, b)


def test_proposal_draws_and_search_budget_match():
    model, x, g = dummy()
    population = {}
    streams = {}
    for kind in METHODS:
        solver = Proposals(model, kind)
        assert type(solver).cost is ArcSearch.cost
        assert solver.m is model and solver.keep == 8
        assert solver.n == 192 and solver.h == 14 and solver.iters == 2
        torch.manual_seed(1234)
        population[kind] = solver.approach(x, g, 144)
        streams[kind] = torch.get_rng_state()
    for kind in METHODS:
        torch.testing.assert_close(streams["fiber"], streams[kind])
    for kind, cls in [("fiber", ArcSearch), ("static", Static), ("smooth", Smooth)]:
        base = cls(model, **BUDGET)
        torch.manual_seed(1234)
        if kind == "smooth":
            torch.rand(len(x), 144, 14)
        torch.testing.assert_close(base.approach(x, g, 144), population[kind])
    torch.testing.assert_close(population["chord"], flatten_prefix(population["fiber"]))


@pytest.mark.parametrize("kind", METHODS)
def test_exactly_384_plans_ranked_per_decision(kind):
    model, x, g = dummy()
    solver = Proposals(model, kind)
    counts = []

    def rank(state, goal, actions, scale):
        counts.append(tuple(actions.shape))
        return actions.square().sum((-1, -2))

    solver.cost = rank
    warm = torch.rand(2, 8, 14, 2)
    solver(x, g, warm, torch.ones(2))
    assert counts == [(2, 192, 14, 2), (2, 192, 14, 2)]


def test_transfer_registration():
    from experiments.transfer.records import LOCK, inputs, load_cases, read, sha

    assert sha(LOCK) == "4e5a820b28ee1f48c3349ed1718e3bffbbd2357f365833cf6eb4df58b3a47ec9"
    frozen = read(LOCK)
    assert frozen.pop("utc")
    assert frozen == inputs()
    np.testing.assert_array_equal(load_cases(), sample())
    assert frozen["design"]["trials"] == 34560
