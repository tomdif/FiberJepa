"""Tests for transfer controllers outside the fixed four-task comparison."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fiber.accelerated import Captured, phase
from fiber.continuation import Retry, align, predicted_displacement, remaining
from fiber.milestones import Waypoint, next_goal
from fiber.mobility import Guided, Mobility, Settings, appearance_table, labels, rates
from fiber.path_prior import PathPrior, basis, condition
from fiber.receding import CONFIGS, Refine
from fiber.shared.interaction import response
from fiber.shared.lens import inverse
from fiber.shared.parts import product
from fiber.shared.tracker import Tracker
from fiber.sweep import Arc, curved, samples

CENTERS = json.loads(Path("benchmarks/shared/palette.json").read_text())["centers"]


@pytest.fixture(autouse=True)
def local_rng():
    n = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8712)
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(n)


def features():
    k = torch.zeros(2, 3, 5, 2)
    k[:, :, 0, 0] = k[:, :, 1, 1] = torch.tensor([0.03, 0.02, 0.01])
    z = torch.tensor([[-0.04, 0.12, 0.0, 0.3, 1.0, 0.0]]).repeat(2, 1)
    g = torch.tensor([[0.28, 0.2, -0.4, 0.34, -0.5, 0.8660254]]).repeat(2, 1)
    return SimpleNamespace(
        state=z,
        goal=g,
        kernel=k.flatten(1, 2),
        back=inverse(k.sum(1)),
        context=torch.full((2, 9), 0.25),
        active=torch.tensor([1.0, 0.0]),
        turn=torch.ones(2),
    )


def test_memory_and_summed_endpoint_identity():
    view = features()
    h = torch.randn((2, 5, 5))
    u = torch.randn((2, 11, 25, 5)) * 0.07
    y = predicted_displacement(view, h, u)
    p = response(view.state[:, None], h[:, None].expand(2, 11, 5, 5), u, view.kernel[:, None])
    torch.testing.assert_close(y, p[..., -1, :] - view.state[:, None, :2])
    fixed = align(view, h, u, 6)
    projected = predicted_displacement(view, h, fixed)
    goal = (view.goal - view.state)[:, None, :2].expand_as(projected)
    torch.testing.assert_close(projected, goal, atol=3e-6, rtol=0)
    assert fixed.abs().max() <= 1
    with pytest.raises(ValueError):
        predicted_displacement(view, h, u[:, :, :1])


def test_clocks_do_not_erase_late_feedback():
    assert list(map(phase, range(0, 70, 5))) == list(range(0, 70, 5))
    assert phase(70) == 45 and phase(85) == 60 and phase(150) == 50
    for i in range(0, 500, 5):
        assert (i - phase(i)) % 25 == 0 and (i >= 45) == (phase(i) >= 45)
    with pytest.raises(ValueError):
        phase(1)
    with pytest.raises(ValueError):
        phase(-25)
    assert [remaining(Retry(), j) for j in range(0, 75, 5)] == [
        5,
        4,
        3,
        2,
        1,
        8,
        7,
        6,
        5,
        4,
        3,
        2,
        1,
        5,
        4,
    ]
    with pytest.raises(ValueError):
        Retry(schedule=(4, 0))


def test_path_curvature_and_waypoints():
    v = features()
    cfg = Arc()
    u = curved(v, torch.zeros((2, 25, 5)), samples(cfg.count), cfg)
    assert u.shape == (2, cfg.count, 25, 5) and torch.isfinite(u).all()
    assert u[:, :, 4].std() > 0
    sums = (v.goal[:, :2] - v.state[:, :2])[:, None] @ v.back
    torch.testing.assert_close(u.sum(2), sums.expand(-1, cfg.count, -1), rtol=1e-5, atol=2e-5)
    sub = next_goal(v, Waypoint())
    assert torch.equal(sub[1], v.goal[1]) and not torch.equal(sub[0], v.goal[0])
    with pytest.raises(ValueError):
        Arc(count=42)


def table():
    return dict(
        kernel=torch.zeros(24, 5, 2),
        quality=torch.zeros(24),
        samples=torch.zeros(24),
        context=torch.zeros(24, 24),
        visited=torch.zeros(24, 24),
        radius=torch.zeros(24),
    )


def test_appearance_codes_and_support():
    centers = np.asarray(CENTERS, dtype=np.float32)
    codes = appearance_table(centers)
    rgb = np.random.default_rng(36317).integers(0, 256, size=(11, 13, 3), dtype=np.uint8)
    got = labels(rgb, codes)
    mid = (rgb.astype(float) // 8) * 8 + 4
    expected = ((mid[:, :, None] - centers) ** 2).sum(-1).argmin(-1)
    np.testing.assert_array_equal(got, expected)
    t = table()
    t["kernel"][2, :2, :] = torch.eye(2) * 0.04
    t["quality"][2] = 1
    t["context"][2, :2] = torch.tensor([200.0, 800.0])
    t["visited"][2, 1] = 1000.0
    _, avoid, trust = rates({k: x.numpy() for k, x in t.items()})
    assert avoid[2, 0] and not avoid[2, 1] and trust[2] == 1
    assert np.count_nonzero(trust) == 1


def test_route_guidance_uses_only_open_appearance():
    field = Mobility(table(), torch.tensor(CENTERS), Settings())
    wall = np.zeros((64, 64), bool)
    wall[:43, 31:35] = True
    points = field.route(wall, np.array([4, 7]), np.array([60, 7]), 2.0)
    assert points[:, 1].max() > 42 and len(field.cache) == 1
    assert not wall[points[:, 1].astype(int), points[:, 0].astype(int)].any()
    same = field.route(wall, np.array([4, 7]), np.array([60, 7]), 2.0)
    np.testing.assert_array_equal(same, points)
    other = Mobility(table(), torch.tensor(CENTERS), Settings(straight=True))
    assert other.route(wall, np.array([4, 7]), np.array([60, 7]), 2.0).shape == (2, 2)


@torch.inference_mode()
def test_no_route_reproduces_unguided_for_two_widths():
    net = Tracker(CENTERS, flow=False).eval()
    raw = Refine(net, "cpu", CONFIGS["once"])
    mapped = Guided(net, "cpu", CONFIGS["once"], {}, table(), Settings())
    assert mapped.meta["forecasts"] == 225 and mapped.meta["calibration_values"] == 1464
    images = np.random.default_rng(14341).integers(0, 256, size=(2, 112, 112, 3), dtype=np.uint8)
    for n in (2, 5):
        mem_a = mem_b = [None] * 2
        obs = SimpleNamespace(
            current=images, goal=images[::-1], history=np.zeros((2, 5, n), np.float32), replan=False
        )
        for t in range(2):
            a, mem_a = raw.recurrent(obs, mem_a)
            b, mem_b = mapped.recurrent(obs, mem_b)
            assert a.shape == (2, 25 - t * 5, n)
            np.testing.assert_array_equal(a, b)
            obs.history = a[:, :5].copy()
            obs.replan = True
    with pytest.raises(ValueError, match="CUDA"):
        Captured(mapped)
    with pytest.raises(ValueError, match="Clock"):
        mapped.recurrent(obs, [None] * 2)


def test_conditional_motion_coordinates_are_rotation_invariant():
    v = features()
    u = torch.randn(2, 2)
    rotation = torch.tensor([0.0, 1.0])

    def rotate(z):
        return product(z.unflatten(-1, (3, 2)), rotation).flatten(-2)

    info = [v.context[:, :1], v.context[:, 1:2], torch.full((2, 1), 50.0)]
    first = condition(v.state, v.goal, u, *info)
    other = condition(rotate(v.state), rotate(v.goal), product(u, rotation), *info)
    torch.testing.assert_close(first, other)


def test_learned_deviations_do_not_change_net_response():
    net = PathPrior()
    assert sum(q.numel() for q in net.parameters()) == 580340
    v = features()
    h = torch.randn(2, 5, 5)
    count = 7
    for n in (5, 10, 15, 25):
        modes = basis(n, 10, "cpu")
        torch.testing.assert_close(modes @ modes.T, torch.eye(len(modes)), rtol=0, atol=2e-6)
        moves = net.sample(v, h, n, torch.randn(count, 10, 2), torch.linspace(10, 75, count))
        assert moves.shape == (2, count, n, 5)
        torch.testing.assert_close(moves.sum(2), torch.zeros(2, count, 5), atol=0.00006, rtol=0)
    loss = net.objective(torch.randn(8, 12), torch.randn(8, 10, 2), torch.ones(8, 1))
    loss.backward()
    assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in net.parameters())


@torch.inference_mode()
def test_unified_clock_and_memory_at_retry_boundaries():
    from fiber.retry import TRIALS, Flexible
    from fiber.unified import Session

    net = Tracker(CENTERS, flow=False).eval()
    latent = PathPrior()
    info = {"updates": 58_000, "prior_spec": {"steps": 18_000}}
    wider, same = [
        Flexible(net, "cpu", info, table(), latent, TRIALS[rule]) for rule in ("widen", "same")
    ]
    x, g = np.random.default_rng(8).integers(0, 256, size=(2, 112, 112, 3), dtype=np.uint8)
    short, full = [Session(agent, g, 2) for agent in [same, wider]]
    for t in range(0, 100, 5):
        a = full.advance(x)
        assert a.shape == (5, 2) and np.abs(a).max() <= 1.000001
        assert full.memory[0] == t + 5
        horizon = 25 - t % 25 if t < 50 else 40 - (t - 50) % 40
        assert full.memory[2].shape == (horizon - 5, 5)
        if t < 50:
            np.testing.assert_array_equal(a, short.advance(x))
    fresh = Session(wider, g, 5)
    assert fresh.advance(x).shape == (5, 5)
    assert fresh.memory[0] == 5 and full.memory[0] == 100


def test_ten_command_comparison_uses_one_observation():
    from experiments.shared.unified_public import HeldFrame

    class Recorder:
        step = 5
        meta = {"commit": 5}

        def __init__(self):
            self.calls = []

        def recurrent(self, obs, memory):
            self.calls.append((obs, memory))
            return np.full((len(memory), 5, 2), len(self.calls) / 4, np.float32), [
                len(self.calls)
            ] * len(memory)

    base = Recorder()
    wrapper = HeldFrame(base)
    history = np.zeros((2, 5, 2), np.float32)
    x, g = object(), object()
    obs = SimpleNamespace(current=x, goal=g, history=history, replan=False)
    u, state = wrapper.recurrent(obs, [None, None])
    assert len(base.calls) == 2 and u.shape == (2, 10, 2)
    assert base.calls[0][1] == [None, None] and base.calls[1][1] == [1, 1] and state == [2, 2]
    assert all(o.current is x and o.goal is g for o, _ in base.calls)
    np.testing.assert_array_equal(base.calls[1][0].history, u[:, :5])
    assert base.calls[1][0].replan and not obs.replan
    assert (u[:, :5] == 0.25).all() and (u[:, 5:] == 0.5).all()


@torch.inference_mode()
def test_omission_bound_on_mixed_confidences_and_both_clocks():
    from types import MethodType

    from fiber.bounded import conditional
    from fiber.retry import DEFAULT, Flexible

    net = Tracker(CENTERS, flow=False).eval()
    prior = PathPrior()
    info = {"updates": 58_000, "prior_spec": {"steps": 18_000}}
    actor = Flexible(net, "cpu", info, table(), prior, DEFAULT)
    actor.counts = dict(eligible=0, skipped=0, requests=0)
    actor.tolerance = 0.002
    apply = MethodType(conditional, actor)
    x = torch.randint(0, 256, (2, 112, 112, 3), dtype=torch.uint8)
    h = torch.zeros(2, 5, 5)
    code = actor.net.obs(x)
    seen = torch.ones(2, 1)
    m = actor.net.observe(code, code, h, seen)
    view = actor.lens.read(x, x.flip(0))
    for t, v in [
        (0, [0.001, 1]),
        (25, [0.0, 0.0009]),
        (50, [0.0005, 0.001]),
        (70, [0.002, 0.003]),
        (85, [0.0, 0.0001]),
        (90, [1.0, 0.0]),
    ]:
        active = torch.tensor(v)
        obs = view._replace(active=active)
        args = (code, code.flip(0), h, m, obs, t, None, code)
        a, b = actor.decide(*args), apply(*args)
        assert a.shape == b.shape
        assert ((a - b).abs().amax(dim=(1, 2)) <= 2 * active + 2e-6).all()
        torch.testing.assert_close(a[active > 0.001], b[active > 0.001], rtol=0, atol=0)
    assert actor.counts == {"requests": 12, "eligible": 8, "skipped": 6}
