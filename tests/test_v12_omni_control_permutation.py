import numpy as np
import torch

from experiments.multimodal import omni_v12_control_permutation as fit
from experiments.multimodal import omni_v12_gram_exact as reordered
from experiments.multimodal import omni_v12_stable_cycles as clean


def test_remove_entire_cycle_and_retain_uncontested_signs():
    v = torch.eye(8)
    v[:3] = v[[1, 2, 0]]
    v[7] *= -1
    v[3:5] = v[[4, 3]]
    w = v.clone()
    w[2] *= -1
    fixed = clean.stable(torch.stack([v, v, w]))
    candidate = v.clone()
    candidate[:3] = torch.eye(8)[:3]
    assert torch.equal(candidate, fixed) and torch.equal(fixed @ fixed.T, torch.eye(8))


def test_canonical_gram_exact_same_signed_relabeling():
    torch.manual_seed(17)
    q = torch.randn(12, 6, 4, 8)
    u = torch.randn(12, 4, 4, 8)
    m = torch.ones(12, 8)
    change = torch.eye(8)[torch.randperm(8)]
    change[::2].neg_()
    near = reordered.canonical(u, q, m, "products")
    far = reordered.canonical(u @ change, q @ change, m, "products")
    assert torch.equal(near, far)


def test_uninformative_support_keeps_identity():
    torch.manual_seed(200)
    net = fit.core.Model().eval()
    n = fit.CALIBRATE + fit.VALIDATE
    ref = torch.zeros(n, 4, 7, 7, 8)
    u = torch.zeros(n, 4, 4, 8)
    for f in [fit.decide, clean.decide]:
        result, info = f(net, ref, u, torch.ones(8))
        assert not info["take"] and np.max(np.abs(info["validation"])) == 0
        assert torch.equal(result, torch.eye(8))


def test_hidden_orthogonal_change_and_irrelevant_inactive_input():
    torch.manual_seed(144)

    class Demo:
        @staticmethod
        def action(features):
            return features[..., :32]

        @staticmethod
        def observe(v):
            return fit.core.scale(v[..., :4, :1, :].reshape(len(v), 4, 32))

    x = torch.randn(12, 4, 4, 8)
    x[..., 3:] = 0
    lookup = torch.eye(8)[[1, 2, 0, 3, 4, 5, 6, 7]]
    lookup[0] *= -1
    r = torch.zeros(12, 4, 7, 7, 8)
    r[..., :4, 0, :] = torch.asinh(5.0 * x)
    for f in [fit.decide, clean.decide]:
        m, obs = f(Demo(), r, x @ lookup, (torch.arange(8) < 3).float())
        assert obs["take"] and torch.equal(m, lookup.T)
