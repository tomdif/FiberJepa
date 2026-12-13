"""The geometry diagnostic works for both sizes of completed study."""

import csv

import numpy as np
import pytest

from experiments.contour import analyze
from experiments.tempo.design import ROOT, load
from experiments.tempo.travel import distances, groups


def test_pose_report_supports_both_panel_sizes():
    settings, tasks = load()
    with (ROOT / "outcomes.csv").open() as f:
        rows = list(csv.DictReader(f))
    solved = np.array([int(v["tempo_hold"]) > 0 for v in rows]).reshape(len(settings), 40, 3)
    hits = groups(distances(tasks)[..., 2], solved)
    assert [(r["hits"], r["trials"]) for r in hits] == [
        (14590, 14691),
        (6663, 6930),
        (3586, 4671),
        (350, 1296),
        (28, 1212),
    ]
    misses = [(v["pair"], v["task"], v["seed"]) for v in rows if int(v["recovery_hold"]) < 0]
    assert misses == [("180", "34", "42")]


@pytest.mark.parametrize("n", [60, 240])
def test_geometry_checks_full_panel(n, monkeypatch):
    settings, tasks = load()
    monkeypatch.setattr(analyze, "visualize", lambda *args: {"raw": {}, "rectified": {}})
    geo = np.zeros((n, 40, 11))
    geo[..., 0] = 1
    data = analyze.perception(settings[:n], tasks[:n], None, geo, None, None)
    assert np.isfinite(data["median_box_mae_px"])
    with pytest.raises(ValueError, match="Geometry panel"):
        analyze.perception(settings[:n], tasks[:n], None, geo[:-1], None, None)
