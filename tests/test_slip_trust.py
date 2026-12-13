from types import SimpleNamespace

import torch

from experiments.slip.model import MEMORY
from experiments.slip.trust import Risk, features
from experiments.slip.trust_trial import Select


def test_risk_weight_is_per_environment_and_balanced_across_proposals():
    nn = Risk().eval()
    total = torch.randn(4, MEMORY + 1)
    total[:, -1] = torch.tensor([0.0, 1.0, 4.0, 18.0])
    total[0].zero_()
    dst = torch.empty(4 * 11, 1)
    p = SimpleNamespace(solver=SimpleNamespace(total=total, effects=SimpleNamespace(strength=dst)))
    solve = SimpleNamespace(solve=lambda x, y: y)
    for tag in ("hard", "soft", "confident", "after"):
        control = Select(p, nn, tag, solve)
        val = control.solve(torch.zeros(4, 15), 32)
        assert val == 32
        assert (dst >= 0).all() and (dst <= 1).all()
        assert dst[0] == 0
        torch.testing.assert_close(dst.view(4, 11), control.last.expand(-1, 11))
    assert dst[11:].min() == 1


def test_confidence_prefers_lower_risk_and_keeps_first_push_frozen():
    risk = Risk().eval()
    with torch.no_grad():
        risk.net[-1].weight.zero_()
        bias = risk.net[-1].bias
        bias.copy_(torch.tensor([0.5, 0.0, -0.5]))
        x = torch.zeros(3, MEMORY + 1)
        x[1:, -1] = 1
        f = features(x)
        for tag in ("hard", "soft", "confident"):
            a = risk.choose(f, tag)
            assert a[0] == 0 and a[1:].min() > 0.99
        bias.mul_(-1)
        assert risk.choose(f, "soft").max() < 0.01
        assert not risk.choose(f, "hard").any()
