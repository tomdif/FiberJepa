import pytest
import torch

from experiments.tempo.reclaim import TRIALS, Reclaim, Turn


def test_stops_and_idle_rows_do_not_extend_themselves(monkeypatch):
    r = Reclaim(4, "cpu", pause=15, limit=4)
    r.cool = torch.tensor([0, 3, 0, 0])
    r.usage = torch.tensor([1, 1, 1, 1])
    r.phase = torch.tensor([4, 0, 2, 2])
    r.age = torch.tensor([4, 5, 4, 3])

    def rule(self, *args):
        self.cool = torch.tensor([2, 2, 0, 0])
        self.phase = torch.tensor([0, 0, 2, 2])
        return torch.ones(4, 2), self.phase > 0

    monkeypatch.setattr(Turn, "command", rule)
    cmd, use = r.command(None, None, None, None, torch.zeros(4, 2), None)
    assert r.cool.tolist() == [15, 2, 15, 0]
    assert r.phase.tolist() == [0, 0, 0, 2]
    assert use.tolist() == [False, False, False, True]
    assert cmd[:, 0].tolist() == [0.0, 0.0, 0.0, 1.0]


def test_real_countdown_cannot_retrigger_handoff():
    r = Reclaim(1, "cpu", pause=15, limit=0)
    x = torch.zeros(1, 15)
    x[:, 2:4] = 111.5
    x[:, 4] = 1.0
    boxes = torch.ones(1, 8)
    kernel = torch.eye(2).repeat(4, 1, 1)
    r.cool += 15
    r.usage += 1
    for i in reversed(range(15)):
        u, use = r.command(
            x, x[:, :6], boxes, kernel, torch.zeros(1, 2), torch.ones(1, dtype=torch.bool)
        )
        assert r.cool.item() == i and not use.item()


def test_all_schedules_valid():
    for prefix, pause, limit, params in TRIALS.values():
        assert 0 <= prefix <= 16
        Reclaim(1, "cpu", pause=pause, limit=limit, **params)
    with pytest.raises(ValueError):
        Reclaim(1, "cpu", pause=0, limit=80)
