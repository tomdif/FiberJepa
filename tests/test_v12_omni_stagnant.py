from types import SimpleNamespace

import pytest
import torch

from experiments.multimodal import omni_v12_stagnant as rule


def test_window_requires_missed_progress():
    measured = [8, 7, 6, 5, 4, 4, 5, 6]
    predicted = [1, 1, 1, 1, 4, 4.5, 5]
    assert rule.select(measured, predicted)
    assert not rule.select(measured[:-1] + [3.99], predicted)
    assert not rule.select(measured, predicted[:-1] + [6.0])
    with pytest.raises(AssertionError):
        rule.select(measured[:-1], predicted)


@pytest.mark.parametrize("flat", [True, False])
def test_freeze_and_guard(monkeypatch, flat):
    def predict(net, z, g, v, mask, last, remaining, kind):
        roots, tails = rule.base.pool(torch.ones(16, 8, 4, 8) * 0.3, last[0], mask[0], torch.zeros(4, 2, 8))
        cmds = torch.cat((roots[:, None], tails), 1)
        pred = z.new_zeros(32, 4, *z.shape[1:])
        cost = rule.base.score(z, g, pred, z.new_zeros(32), cmds)
        k = int(cost.argmin())
        return roots[k], dict(pick=k)

    monkeypatch.setattr(rule.base, "predict", predict)
    flags = {}
    for name in rule.KINDS:
        reads = []
        net = SimpleNamespace(world=SimpleNamespace(encode_action_block=None))
        agent = rule.Planner(net, None, name)

        def encode(x):
            reads.append(x)
            return torch.full((1, 3, 2), float(x[0]))

        agent.encode = encode
        for i in range(13):
            agent.plan([10 if flat else 20 - i], [0], 3)
        assert len(reads) == 14
        assert agent.switch == flat
        flags[name] = [a["changed"] for a in agent.events]
        assert [a["guard"] for a in agent.events] == [None] * 7 + [flat] * 6
    assert flags["open"] == [False] * 13
    assert flags["delayed"] == [False] * 7 + [True] * 6
    assert flags["guarded"] == [False] * 7 + [flat] * 6
