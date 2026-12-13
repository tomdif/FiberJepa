"""Test the observation contract, frame equivariance and two-pass search."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.shared.settings import ARC, TRIALS
from fiber.shared.interaction import response
from fiber.shared.lens import inverse, reliability
from fiber.shared.local import changes, previous_motion
from fiber.shared.parts import Parts, product
from fiber.shared.passage import Passage, Search, interpolate
from fiber.shared.roles import Roles, orientation, tapped
from fiber.shared.tracker import PROBES, Plan, Tracker, load

COLORS = json.loads(Path("benchmarks/shared/palette.json").read_text())["centers"]


@pytest.fixture
def net():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17158)
        count = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            yield Tracker(COLORS, flow=False).eval()
        finally:
            torch.set_num_threads(count)


def test_rotating_one_region():
    measure = Parts([[252, 0, 0]] + [[0, 0, 0]] * 23)
    image = torch.zeros((1, 112, 112, 3), dtype=torch.uint8)
    image[:, 27:40, 20:64, 0] = 252
    image[:, 40:81, 36:48, 0] = 252
    stack = torch.cat([image.rot90(-i, (1, 2)) for i in range(4)])
    obs = measure(stack)[:, 0]
    vector = torch.tensor([0.0, 1.0])
    for f in [orientation(obs), obs[:, 1:3], obs[:, 8:10]]:
        torch.testing.assert_close(product(f, vector), f.roll(-1, 0), atol=0.0003, rtol=0.0001)
    assert torch.isfinite(measure(torch.zeros_like(image))).all()
    assert torch.all(obs[:, 0] > 2)


def test_changes_and_local_history():
    phi = torch.tensor([3.13, -3.10, -3.09, 0.0])
    z = torch.cat((torch.zeros(4, 4), torch.stack((phi.cos(), phi.sin()), -1)), 1)[None]
    m = changes(z)
    assert 0 < m[0, 0, 2] < 0.06
    past = previous_motion(z)
    assert torch.equal(past[:, 1:], m[:, :-1]) and torch.all(past[:, 0] == 0)
    z[:, 2:] = 0
    assert torch.equal(previous_motion(z)[:, :2], past[:, :2])
    h = torch.arange(25.0).view(1, 5, 5)
    seq = torch.arange(25.0, 50.0).view(1, 5, 5)
    steps = tapped(h, seq)
    assert torch.equal(steps[:, 0], torch.cat((seq[:, 0], h[:, 4], h[:, 3]), 1))
    mat = torch.zeros(1, 15, 2)
    mat[0, 0, 0] = 0.25
    mat[0, 6, 1] = 0.5
    out = response(z[:, 0], h, seq, mat)
    torch.testing.assert_close(out[0, 0], torch.tensor([6.25, 10.5]))


def test_calibration():
    k = torch.zeros(3, 5, 2)
    k[0, 0, 0] = k[0, 1, 1] = 1
    k[1] = 1
    a = inverse(k)
    assert torch.isfinite(a).all() and torch.count_nonzero(a[2]) == 0
    torch.testing.assert_close(a[0] @ k[0], torch.eye(2), atol=0.0002, rtol=0)
    trust = reliability(torch.linspace(0, 1, 21))
    assert torch.all(trust.diff() > 0) and trust[0] == 0 and trust[-1] > 0.98
    attention = Roles()
    x = torch.zeros(4, 24, 10)
    pair = attention.identify(x)
    assert (pair[:, 0] != pair[:, 1]).all()


def test_interpolation():
    knots = torch.tensor([[[0.0, 0.2, 0.7, 1.0]]])
    v = torch.tensor([[[[0.0, 1.0], [2.0, 3.0], [3.0, 3.0], [0.1, 0.3]]]])
    u = interpolate(v, knots, 10)
    torch.testing.assert_close(u.sum(-2), v[..., -1, :] - v[..., 0, :])
    torch.testing.assert_close(u[..., :2, :].sum(-2), v[..., 1, :] - v[..., 0, :])


@pytest.mark.parametrize("key", ["arc", "angle", "arcwide", "no_reuse"])
@torch.inference_mode()
def test_each_fiber(net, key):
    plan = Passage(net, "cpu", TRIALS[key])
    frame = torch.randint(0, 256, (2, 112, 112, 3), dtype=torch.uint8)
    view = net.lens.read(frame, frame.flip(1))
    dummy = torch.empty(2, 0)
    for length in (5, 10, 15, 20, 25):
        base = torch.rand(2, length, 5) * 2 - 1
        base[0, :, 1] = 1.0
        base[1, :, 2] = -1.0
        variants = plan.bank(dummy, dummy, dummy, view, base, -base)
        assert variants.size(1) == plan.rule.size()
        assert torch.equal(variants[:, 0], base) and variants.abs().max() <= 1
        torch.testing.assert_close(
            variants.sum(-2),
            base[:, None].sum(-2).expand(-1, variants.size(1), -1),
            atol=0.0002,
            rtol=0,
        )
    assert plan.meta["forecasts"] == plan.rule.size() + 8 * plan.rule.again


@pytest.mark.parametrize("augmented", [False, True])
def test_identical_inputs_across_actuator_counts(net, augmented):
    engine = Passage(net, "cpu", ARC) if augmented else Plan(net, "cpu", PROBES["second"])
    rng = np.random.default_rng(202635)
    rgb = rng.integers(256, size=(2, 224, 224, 3), dtype=np.uint8)
    prev = rng.uniform(-1, 1, (2, 5, 2)).astype(np.float32)

    def sample(width, again=False):
        return SimpleNamespace(
            current=rgb,
            goal=rgb[::-1].copy(),
            history=np.pad(prev, ((0, 0), (0, 0), (0, width - 2))),
            replan=again,
        )

    u, memory = engine.recurrent(sample(2), [None, None])
    v, _ = engine.recurrent(sample(5), [None, None])
    assert np.array_equal(u, v[..., :2]) and u.shape == (2, 25, 2)
    move, _ = engine.recurrent(sample(2, True), memory)
    assert move.shape == (2, 20, 2) and np.abs(move).max() <= 1
    with pytest.raises(ValueError):
        engine.recurrent(sample(2), memory)
    with pytest.raises(ValueError):
        engine.recurrent(sample(2, True), [None, memory[0]])


def test_incomplete_checkpoints_are_rejected(tmp_path):
    path = tmp_path / "partial.pt"
    torch.save(dict(variant="tracker", step=4, steps=10, small=False), path)
    with pytest.raises(ValueError):
        load(path)
    with pytest.raises(ValueError):
        Search(bends=0, reuse=True)
    with pytest.raises(ValueError):
        Search(local_bias=1.1)


def test_stall_control_needs_unfinished_motion():
    from fiber.shared.passage import sustain

    v = torch.zeros(1, 5, 5)
    v[..., 0] = 0.2
    h = v.clone()
    stationary = torch.zeros(1, 5)
    calibrated = torch.ones(1)
    uncertain = torch.zeros(1)
    cfg = TRIALS["braced"]
    assert torch.equal(sustain(v, h, cfg, 40, stationary, uncertain), v)
    assert torch.equal(sustain(v, h, cfg, 45, stationary, calibrated), v)
    assert torch.equal(sustain(v, h, cfg, 45, h.mean(1), uncertain), v)
    assert torch.equal(sustain(v, -h, cfg, 45, stationary, uncertain), v)
    strong = sustain(v, h, cfg, 45, stationary, uncertain)
    assert strong.max() > 0.2 and strong.max() <= 1
    assert torch.count_nonzero(strong[..., 1:]) == 0


@torch.inference_mode()
def test_second_deadline_preserves_first_solution(net):
    from fiber.shared.passage import lead

    x = torch.randn(2, 133)
    state = net.backbone.observe(x, x, torch.zeros(2, 5, 5), torch.zeros(2, 1))
    base, _ = net.backbone.path(x, x, state, 1)
    rule = TRIALS["offset"]
    v = torch.zeros(len(x))
    assert torch.equal(lead(x, state, base, v, net.backbone, rule, 45), base)
    base, _ = net.backbone.path(x, -x, state, 1)
    assert torch.equal(lead(x, state, base, v, net.backbone, rule, 20), base)
    assert torch.equal(lead(x, state, base, 1 - v, net.backbone, rule, 45), base)
    adjusted = lead(x, state, base, v, net.backbone, rule, 45)
    assert torch.isfinite(adjusted).all() and not torch.equal(base, adjusted)
    assert adjusted.abs().max() <= 1
