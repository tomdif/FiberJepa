"""Check the historical comparison without any raw observations or simulation."""

import csv
import io
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from experiments.shared import combined_repeat as run
from experiments.shared import combined_replay_report as report


def test_reference_clock_does_not_read_hidden_observations(monkeypatch):
    seen = []

    def policy(width):
        def act(obs, memory):
            row = obs.current
            seen.append((row, width))
            assert memory == [row if row else None]
            return np.arange(row, row + width)[None, :, None], [row + width]

        return act

    monkeypatch.setattr(run.response, "Calibrated", lambda *_: SimpleNamespace(recurrent=policy(5)))
    model = SimpleNamespace(
        policy=SimpleNamespace(actor=None), spec=None, recurrent=policy(10), meta={}
    )
    for budget in (30, 90, 210):
        seen.clear()
        actor = run.last_look(model, budget)
        m = [None]
        u = []
        for i in range(0, budget, 5):
            x = SimpleNamespace(current=i) if i in run.calls(budget) else object()
            v, m = actor.recurrent(x, m)
            u.extend(v.ravel().tolist())
        assert [t for t, _ in seen] == run.calls(budget)
        assert [d for _, d in seen] == [10] * (budget // 10 - 1) + [5, 5]
        assert u == list(range(budget))


def test_regression_coverage_and_summary(monkeypatch, tmp_path):
    pairs = run.grid()
    assert sum(b.n for b, _ in pairs if b.clock == "final") == 3522
    assert len(pairs) == 168
    proof = tmp_path / "proof.json"
    proof.write_text("{}")
    monkeypatch.setattr(report, "PREFIX", proof)
    monkeypatch.setattr(report, "earlier", lambda b: np.zeros((b.n, 3), np.int32))
    stream = io.StringIO()
    w = csv.writer(stream)
    w.writerow(report.HEADER)
    for b, s in pairs:
        if b.clock == "final":
            assert (replace(b, clock="ten"), s) in pairs
        for i in range(b.n):
            w.writerow([*report.fields(b, s, i), b.budget if s else 0, "88" * 32])
    summary = report.summary(stream.getvalue(), {"pairs": 3522})
    assert summary["attempts"] == 53850
    assert sum(x["comparison"]["wins"] for x in summary["panels"]) == 35900
    assert sum(x["different"] for x in summary["prefix_outcomes"]) == 0
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
