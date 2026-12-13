import csv
import io

import numpy as np
import pytest

from experiments.revisit import audit


def test_all_views_must_match(monkeypatch):
    labels = [("pushobj_shift", "I", 100, k, k, 30, 0, 0, 0) for k in range(2)]
    monkeypatch.setattr(audit, "schedule", lambda: (("space", 0, label) for label in labels))
    previous = {}
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(audit.FIELDS)
    for k, label in enumerate(labels):
        row = ["test", "space", 0, *label, "a" * 64, "b" * 64, 5 * k, "c" * 64, "d" * 64]
        w.writerow(row)
        previous["space", 0, *label[:4]] = dict(zip(audit.FIELDS, row, strict=True))
    s = buf.getvalue()
    compared, table = audit.match(s, previous)
    assert compared["space"]["I"] == {"trials": 2, "commands": 2, "frames": 2}
    assert table["space", 0, "pushobj_shift"] == [0, 5]
    for bad in (
        s.replace("a" * 64, "e" * 64),
        s.replace("b" * 64, "f" * 64),
        s + s,
        s.replace(",5,", ",4,"),
    ):
        with pytest.raises(ValueError):
            audit.match(bad, previous)


def test_public_draws_and_repeats():
    rows = list(audit.schedule())
    assert len(rows) == 6300
    assert all(k[2][1] in ("T", "L", "Z", "+", "small_tee", "I", "square") for k in rows)
    labels = [("pushobj", "T", 100, k, k, k, 0, int(k == 1), 0) for k in range(2)]
    old = np.array([[0, 0, 5], [25, 25, 45]])
    new = np.array([[25, 25, 5], [30, 30, 45]])
    x = audit.contrast(new, old, labels)
    assert x["25"]["change_pp"] == 0.0
    assert x["25"]["wins"] == x["25"]["losses"] == 2
    assert x["100"]["change_pp"] == pytest.approx(100 / 3)
    assert x["25"]["excluding_selection"]["n"] == 1
