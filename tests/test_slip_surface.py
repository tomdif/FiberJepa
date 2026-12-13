import csv
import io

import numpy as np
import pytest

from experiments.slip import surface as design
from experiments.slip import surface_report as report


def test_materials_are_disjoint_in_the_actual_solver_precision():
    a = design.coefficients()
    assert a == design.coefficients()
    mu = np.asarray(a, dtype=np.float32)
    assert mu.shape == (128, 3) and (mu[:, 0] == np.float32(0.3)).all()
    assert (mu[:, 1] >= 0.04).all() and (mu[:, 1] <= 0.24).all()
    assert (mu[:, 2] >= 0.4).all() and (mu[:, 2] <= 0.95).all()
    assert len(np.unique(mu[:, 1:])) == 256
    exclude = np.asarray([*design.FRICTION, *design.LEVELS], dtype=np.float32)
    assert not np.isin(mu[:, 1:], exclude).any()


def test_repeated_baseline_references_are_not_extra_episodes(monkeypatch, tmp_path):
    lock = tmp_path / "lock.json"
    lock.write_text("{}")
    monkeypatch.setattr(report, "LOCK", lock)
    monkeypatch.setattr(report, "GROUPS", 3)
    monkeypatch.setattr(report, "COUNT", 2)
    output = io.StringIO()
    csvfile = csv.writer(output)
    csvfile.writerow(report.COLS)
    values = design.coefficients(3)
    for j, grips in enumerate(values):
        for tag, seed in design.runs():
            for label, mu in zip(report.LEVEL, grips, strict=True):
                for i in range(2):
                    score = tag == "shear" and i == 0 and label == "lower"
                    csvfile.writerow([j, i, tag, seed, label, mu, 16, 25 if score else -1])
    ledger = output.getvalue()
    decoded = report.decode(ledger, values)
    result = report.score(decoded, draws=100)
    assert result["attempts"] == 19 * 3 * 3 * 2
    assert result["arms"]["tempo"]["shift"]["n"] == 12
    assert result["arms"]["shear"]["shift"]["n"] == 36
    assert result["arms"]["shear"]["shift"]["hits"] == 9
    comp = result["contrasts"]["shear__tempo"]["shift"]
    assert comp["wins"] == 9 and comp["pp"] == 25 and not comp["primary"]
    target = result["contrasts"]["shear__pressure"]
    assert target["shift"]["family_interval_pp"] == [25.0, 25.0]
    assert target["shift"]["evidence_of_gain"]
    assert not target["lower"]["primary"]
    assert sum(arm["primary"] for d in result["contrasts"].values() for arm in d.values()) == 4
    with pytest.raises(ValueError, match="Bad hold"):
        report.decode(ledger.replace(",16,25", ",17,25"), values)
    with pytest.raises(ValueError, match="order"):
        report.decode(ledger.replace("nominal,0.3", "nominal,0.4"), values)
