import numpy as np

from experiments.clear.analyze import check
from experiments.clear.history import windows


def test_causal_window_never_reads_current_action():
    a = np.arange(60, dtype=np.float32).reshape(30, 2)
    pairs = [
        dict(start_row=5, start_step=0),
        dict(start_row=9, start_step=2),
        dict(start_row=15, start_step=7),
    ]
    h = windows(a, pairs)
    assert h.shape == (3, 5, 2)
    assert not h[0].any() and not h[1, :3].any()
    np.testing.assert_array_equal(h[1, 3:], a[7:9])
    np.testing.assert_array_equal(h[2], a[10:15])


def test_clear_reports_keep_tasks_levels_and_fits_separate():
    d = check()
    assert d["pusht"]["strict"]["fiber"]["per_fit"] == [300] * 3
    assert d["cube"]["strict"]["fiber"]["per_fit"] == [263, 264, 262]
    assert d["tworoom"]["strict"]["distinct_pairs"] == 287
    for levels in d.values():
        for row in levels.values():
            assert row["first_plan"] <= row["fiber"]["solved"] <= row["fiber"]["attempts"] == 900
            for k, r in row["reference"].items():
                assert sum(r["pairs_ahead_tied_behind"]) == 300
                assert r["attempts"] == (300 if k == "official" else 900)
