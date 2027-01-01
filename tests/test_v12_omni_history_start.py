from types import SimpleNamespace

import pytest
import torch

from experiments.multimodal import omni_v12_history_start as p
from experiments.multimodal.omni_v12_context_actions import indices


def test_causal_support_and_padding():
    a = indices([0, 23, 52, 83], [0, 2, 5, 8])
    assert a.tolist() == [[-1] * 5, [-1, -1, -1, 21, 22], [47, 48, 49, 50, 51], [78, 79, 80, 81, 82]]


def test_input_sign_and_time():
    actual = torch.arange(15, dtype=torch.float).reshape(5, 3)
    for name in p.KINDS:
        u = p.history(actual, 3, name)
        assert not u[:, 3:].any()
        assert torch.equal(u[:, :3], actual * dict(open=0, recent=1, negated=-1, motion=1)[name])
    with pytest.raises(AssertionError):
        p.history(actual[:-1], 3, "recent")


def test_motion_excludes_bias():
    class World:
        def step_twin(self, cur, v, a, m):
            assert not v.any() and not a[-1].any()
            x = cur + a.mean(1)[:, None]
            return x, x

    model = SimpleNamespace(world=World())
    z = torch.randn((1, 7, 8))
    mask = torch.ones(1, 8)
    assert not p.contrast(model, z, mask, torch.zeros(5, 8)).any()
    assert p.contrast(model, z, mask, torch.randn(5, 8)).abs().max() > 0.0001
