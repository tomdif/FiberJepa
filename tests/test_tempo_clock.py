import csv
import io

import pytest

from experiments.tempo import clock_report as report


def test_primary_is_rare_against_spin_at_thirty(monkeypatch):
    monkeypatch.setattr(report, "PAIRS", 4)
    monkeypatch.setattr(report, "COUNT", 2)
    text = io.StringIO()
    w = csv.writer(text)
    w.writerow(report.COLS)
    for j in range(4):
        for fit in report.SEEDS:
            for rule in report.ARMS:
                for i in range(2):
                    improve = rule == "rare" and i == 1
                    w.writerow(
                        (
                            j,
                            i,
                            fit,
                            rule,
                            21 if improve else 22,
                            30 if improve else 31,
                            12 if improve else -1,
                        )
                    )
    encoded = text.getvalue()
    r = report.analyze(encoded, draws=200)
    row = r["comparisons"]["rare__spin"]["30"]
    assert row["primary"] and row["wins"] == 12 and row["pair_wins"] == 4
    assert row["interval95_pp"] == [50.0, 50.0]
    for k, v in r["comparisons"].items():
        for budget, entry in v.items():
            assert entry["primary"] == (k == "rare__spin" and budget == "30")
    with pytest.raises(ValueError, match="Divergence"):
        report.load(encoded.replace("30,12", "30,25"))
    with pytest.raises(ValueError, match="Early"):
        report.load(encoded.replace("spin,22,31,-1", "spin,22,31,9"))
