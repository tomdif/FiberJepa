"""Audit the example, viewer grades and the separate hardware rerun."""

import csv

import numpy as np

from experiments.contour.design import ROOT
from experiments.contour.figure import ASSETS, chart
from experiments.contour.viewer import track
from experiments.transfer.design import BODIES, STEPS
from experiments.transfer.records import read


def test_camera_example_and_results_figure():
    with (ROOT / "fresh.csv").open() as f:
        row = next(csv.DictReader(f))
    assert [int(row[k]) for k in ("pair", "task", "seed")] == [0, 0, 0]
    assert [int(row[k]) for k in ("contour_entry", "contour_hold")] == [14, 23]
    assert [int(row[k]) for k in ("legacy_entry", "legacy_hold")] == [22, -1]
    for name in ("start", "goal"):
        data = (ROOT / f"{name}.png").read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        assert int.from_bytes(data[16:20], "big") == int.from_bytes(data[20:24], "big") == 224
    assert (ASSETS / "contour.svg").read_text() == chart(read(ROOT / "summary.json"))


def test_hold_grades_use_unrounded_states():
    b = next(iter(BODIES.values()))
    cases = np.zeros((2, 2, 5))
    cases[:, 1, 2:4] = [100.0, 100.0]
    pose = np.zeros((2, STEPS, 3))
    pose[..., :2] = [130.0, 100.0] - b.com
    pose[:, 15:, 0] -= 10.0
    pose[1, 15, 0] += 0.0001
    data, flags, entry, held = track(cases, b, pose, np.zeros_like(pose[..., :2]))
    assert np.array_equal(data[0], data[1])
    assert flags[0] ^ flags[1] == 1 << 15
    assert entry.tolist() == [16, 17]
    assert held.tolist() == [25, -1]


def test_repeated_panel_does_not_silently_pool_across_devices():
    d = read(ROOT / "devices.json")
    old = read(ROOT / "summary.json")["prior"]["historical"]
    same = read(ROOT / "physics.json")
    table = np.array(d["held_original_rows_rerun_columns"])
    assert table.sum() == same["attempts"] == d["identical"]["attempts"] == 7200
    assert table[1].sum() == old["historical"] == same["held_before"]
    assert table[:, 1].sum() == old["rerun"]
    assert table[0, 1] + table[1, 0] == old["changed_success"]
    assert old["changed_hold_times"] + d["identical"]["hold_time"] == 7200
    assert same["changed_grade"] == same["changed_time"] == 0
    assert 0 < same["identical"] < same["attempts"]
    assert all(sum(v) == 7200 for v in d["first_difference_zero_means_identical"].values())
