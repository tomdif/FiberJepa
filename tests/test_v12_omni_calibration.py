"""Test domain-free transfer components on CPU with synthetic dynamics."""

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.multimodal import omni_v12_orientation as orientation
from experiments.multimodal import omni_v12_orthogonal as orth
from experiments.multimodal import omni_v12_passive as passive
from experiments.multimodal import omni_v12_projection as projection
from experiments.multimodal import omni_v12_sessions as sessions


@pytest.mark.parametrize("d", range(1, 9))
def test_balanced_and_global_rng_independence(d):
    x = orth.design(d)
    assert len(x) == 2 ** d.bit_length()
    torch.testing.assert_close(x.sum(0), torch.zeros(d), atol=1.0e-6, rtol=0)
    torch.testing.assert_close(x.T @ x, torch.eye(d) * len(x) * 0.55**2)
    rng = torch.get_rng_state()
    b = passive.catalogue(d)
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.equal(b[0], torch.eye(d))
    torch.testing.assert_close(b @ b.mT, torch.eye(d).expand_as(b))
    assert len(torch.unique(b.flatten(1), dim=0)) == len(b)


@pytest.mark.skipif(importlib.util.find_spec("scipy") is None, reason="assignment solver")
@pytest.mark.parametrize("d", [1, 2, 3, 5, 8])
def test_dense_probes_on_linear_response(d):
    x = orth.design(d)
    E = torch.eye(d)
    for B in (E, -E.roll(1, 0)):
        y = x @ B
        costs = torch.cdist(y, torch.cat((E, -E), 0)).square()
        maps, diag = orth.infer(x, costs, y, y)
        torch.testing.assert_close(maps["guard"], B)
        assert diag["trusted"] == bool((E != B).any())
        # A contradictory inverse should block the change.
        got, diag = orth.infer(x, costs, y, -y)
        assert not diag["trusted"]
        torch.testing.assert_close(got["guard"], E)


def test_passive_checks_a_future_observation_and_both_twins():
    e = torch.tensor([[1.0, 1.0], [0.16, 0.12], [0.51, 0.57]])
    assert passive.select([]) == passive.select([e]) == 0
    assert passive.select([e, e]) == 1
    noisy = e.clone()
    noisy[1, 1] = 1.0
    assert passive.select([e, noisy]) == 0
    assert passive.select([e * 0, e * 0]) == 0


def test_session_veto_cannot_choose_an_alternative():
    errors = torch.tensor([[[1.0, 1.0], [0.3, 0.3], [0.5, 0.5]]]).repeat(4, 1, 1)
    good, info = sessions.accept([errors] * 3)
    assert good == info["proposed"] == 1
    changed = errors.clone()
    changed[:, 1] = 1.0
    changed[:, 2] = 0.0
    veto, info = sessions.accept([errors, errors, changed])
    assert veto == 0 and info["proposed"] == 1
    got, meta = sessions.infer(None, [[], [], []], 2)
    assert torch.equal(got, torch.eye(2)) and meta["choice"] == 0


def test_goal_projection_captures_a_correlated_motion():
    # An exact one-dimensional effect across two actuators and all time steps.
    val = torch.linspace(-0.4, 0.4, 24)
    u = torch.zeros(24, 3, 4, 8)
    u[:, :, :, 0] = val[:, None, None]
    u[:, :, :, 1] = -val[:, None, None]
    prediction = val[:, None, None].expand(24, 8, 12)
    goal = torch.full((1, 8, 12), 0.42)
    w = torch.ones(8)
    q = projection.correction(u, prediction, goal, w, False)
    wrong = projection.correction(u, prediction, goal, w, True)
    assert q.shape == (64, 3, 4, 8) and q.abs().max() <= 1
    assert torch.equal(q[..., 0], -q[..., 1]) and not q[..., 2:].any()
    assert (q[..., 0] - 0.42).abs().mean() < (wrong[..., 0] - 0.42).abs().mean()
    null = projection.correction(u, prediction * 0, goal, w, False)
    torch.testing.assert_close(null, u[:16].repeat_interleave(4, 0))


def test_reference_search_diff_is_confined_to_proposals():
    path = Path(projection.__file__)

    def body(src, name):
        mod = ast.parse(src.read_text())
        return next(
            fn
            for cls in mod.body
            if isinstance(cls, ast.ClassDef) and cls.name == name
            for fn in cls.body
            if isinstance(fn, ast.FunctionDef) and fn.name == "run_episode"
        )

    old = body(path.with_name("omni_v10_clear_lewm_strict.py"), "ClearStrictShortHopPlanner")
    new = body(path, "Search")
    changes = []
    for node in ast.walk(new):
        if isinstance(node, ast.If) and "self.variant" in ast.unparse(node.test):
            changes.append(node)
    assert len(changes) == 1
    for node in ast.walk(new):
        if isinstance(getattr(node, "body", None), list) and changes[0] in node.body:
            node.body.remove(changes[0])
    assert ast.dump(old) == ast.dump(new)


def test_display_feed_handles_negative_strides():
    path = Path(orientation.__file__).with_name("omni_v12_view_packed.py")
    ops = ast.parse(path.read_text())
    # Test the actual input adapter without importing the GPU-only simulator.
    ops.body = [
        n for n in ops.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in {"orient", "Feed"}
    ]
    scope = dict(torch=torch, algorithm=orientation)
    exec(compile(ops, str(path), "exec"), scope)
    Image = scope["Feed"]
    x = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(1, 4, 4, 3)[:, :, ::-1, :]
    for transform in range(8):
        obj = Image.__new__(Image)
        obj.hardware = transform
        obj.correction = orientation.inverse(transform)
        np.testing.assert_array_equal(obj.adapt(x), x)
