import pytest
import torch

from experiments.tempo.rescue import SELECT, TRIALS, Turn
from fiber.tempo.sweep import Sweep


def test_turn_applies_only_to_the_current_pry_after_two_commands(monkeypatch):
    seen = []

    def detect(self, *args):
        seen.append(self.pry.tolist())

    monkeypatch.setattr(Sweep, "command", detect)
    r = Turn(5, "cpu", **TRIALS["mix"])
    r.phase = torch.tensor([4, 4, 4, 3, 2])
    r.time = torch.tensor([0, 1, 3, 8, 9])
    r.command(*([None] * 6))
    assert seen[0] == pytest.approx([0.5, -0.1, -0.1, 0.5, 0.5])
    r.phase.zero_()
    r.command(*([None] * 6))
    assert seen[1] == [0.5] * 5


def test_rescue_group_order_and_press_magnitude():
    assert len(set(SELECT)) == 16 and SELECT[0] == 40
    for kw in TRIALS.values():
        r = Turn(4, "cpu", **kw)
        assert r.end >= 2 and 0.01 < r.speed < 0.5 and abs(r.lateral) <= 1
