import torch

from experiments.multimodal import omni_v12_surrogate_policy as model


def test_different_ways_to_use_first_proposal():
    x = torch.randn(3, 4, 8)
    sign = torch.randint(2, (3, 1, 8)) * 2.0 - 1
    for k in model.KINDS:
        a, b = model.condition(k, x, sign)
        if k == "context":
            assert torch.equal(a, x) and not b.any()
        elif k == "pool":
            assert torch.equal(b, x) and not a.any()
        else:
            assert torch.equal(a, b)
            if k == "empty":
                assert not a.any()
            if k == "proposed":
                assert torch.equal(a, x)
            if k == "opposite":
                assert torch.equal(a, -x)
            if k == "scrambled":
                assert torch.equal(a * sign, x)


def test_first_suggestion_does_not_change_sampling_stream():
    class Stub:
        def encode_context(self, z, g, delta, mask, h, last):
            assert not last.any() and not delta.any()
            return z

        def sample(self, ctx, mask, k, steps):
            return torch.rand(1, k, 8, 4, 8)

    net = type("Net", (), {"flow": Stub()})()
    z = torch.rand(1, 256, 9)
    m = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    before = torch.get_rng_state()
    x, s = model.anchor(net, z, z, m)
    assert torch.equal(before, torch.get_rng_state())
    assert not x[:, :, 3:].any() and (s.abs() == 1).all()
    y, t = model.anchor(net, z, z, m)
    assert torch.equal(x, y) and torch.equal(s, t)
