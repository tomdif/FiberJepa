from unittest.mock import patch

import numpy as np
import torch

from experiments.multimodal import omni_v12_live_agreement as method


def test_decide_costs_and_equal_values():
    n = method.rules.approve
    scores = [1.0, 2.0, 2.0, 2.0, 1.0, 2.0, 2.0, 2.0]
    assert not any(n(1.0, scores).values())
    scores[0] = 0.9
    assert not n(1.0, scores)["paired"]
    scores[4] = 0.95
    assert n(1.0, scores)["paired"] and not n(1.0, scores)["margin"]
    scores[5] = 0.7
    assert not n(1.0, scores)["paired"]
    scores[1] = 0.8
    assert n(1.0, scores)["paired"] and n(1.0, scores)["rectangle"]


def test_acceptance_and_denial_are_final():
    def primary():
        return torch.zeros(4, 8), {}

    def act(self, x, g, axes):
        original, _ = method.base.predict()
        use = self.kind == "tempo"
        self.last = (original + float(use))[None]
        if use:
            self.events.append(dict(use=True, same=False, cost=[2.0, 1.0], offer=x))
        else:
            self.events.append({})
        return self.last[:, :, :axes].numpy()

    yes = [0.1, 2.0, 2.0, 2.0, 0.2, 2.0, 2.0, 2.0]
    no = [0.1, 2.0, 2.0, 2.0, 1.0, 2.0, 2.0, 2.0]
    with patch.object(method.base, "predict", primary), patch.object(method.speed.Planner, "plan", act):
        for allow, a, b in [(True, yes, no), (False, no, yes)]:
            runner = method.Planner(None, None, "paired")
            for j, x in enumerate([a, b]):
                u = runner.plan(x, None, 2)
                assert runner.allow == allow and runner.events[-1]["decide"] == (j == 0)
                assert u.shape == (1, 4, 2) and np.all(u == float(allow))
                assert torch.all(runner.last == float(allow))
                assert method.base.predict is primary
