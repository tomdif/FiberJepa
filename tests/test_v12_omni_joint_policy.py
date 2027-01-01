import numpy as np
import torch

from experiments.multimodal import omni_v12_joint_policy as p


def test_gain_requires_both_large_advantage_and_history():
    stats = dict(changed=True, alternative=[0.2] * 4, cost=[0.5] * 32)
    assert not p.margin.allow(stats)
    stats["cost"][0] = 0.38
    assert p.margin.allow(stats)
    stats["changed"] = False
    assert not p.margin.allow(stats)


def test_counterfactual_history_and_computation(monkeypatch):
    def original(*args):
        return torch.full((4, 8), 0.75), dict(pick=7)

    monkeypatch.setattr(p.base, "predict", original)

    class Ref:
        def step_twin(self, z, v, u, mask):
            y = z.clone()
            y[:, :, 1] += 1
            return y, y

    class Net:
        world = Ref()

    def blank(z, v, u, mask):
        return z

    z = torch.zeros(5, 256, 256)
    g = torch.zeros(1, 256, 256)
    tape = torch.zeros(4, 4, 8)
    for kind in p.KINDS:
        out, info = p.action(Net(), blank, kind, z[:4], tape[:3], g, 8, 20, 1)
        assert info["blocks"] == 128 and not info["use"] and (out == 0.75).all()
    out, info = p.action(Net(), blank, "nine", z, tape, g, 8, 6, 1)
    assert info["use"] and info["blocks"] == 72
    np.testing.assert_array_equal(out.numpy(), p.motion.pool(1, tape[-1].numpy(), 8)[0, 0])
    out, info = p.action(Net(), blank, "margin", z, tape, g, 8, 6, 1)
    assert not info["use"] and info["screen"] and info["blocks"] == 200 and (out == 0.75).all()
    out, info = p.action(Net(), blank, "open", z, tape, g, 8, 6, 1)
    assert not info["use"] and not info["screen"] and info["blocks"] == 128
