"""Check that the animated explanation follows its underlying numerical example."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.animate_paths import LENGTH, position, timing
from tools.record_paths import OUTPUT, verify


def test_animation_uses_published_seed_and_simulator():
    log = json.loads(OUTPUT.read_text())
    model = json.loads(Path("benchmarks/pusht-pro/lock.json").read_text())
    assert log["checkpoint"] == model["models"][0]["sha"]
    assert log["simulator"] == model["upstream"]["sim.py"]
    sequence = verify(log)
    # Compare the physical no-contact endpoints to the common learned endpoint.
    distance = np.linalg.norm(sequence[:, -1, :2] - np.asarray(log["nominal_end"]), axis=1)
    assert distance.max() < 0.02
    # Contact can alter even the pusher's path, especially on the straight run.
    actual = np.linalg.norm(sequence[:, -1, 2:4] - np.asarray(log["nominal_end"]), axis=1)
    assert 8 < actual[1] < 9
    for trial, frames in zip(log["trials"], sequence, strict=True):
        forecast = trial["forecast"][-1][-1]
        assert (forecast > 0) == (frames[-1, 6] > 0) == (trial["route"] == "Upper arc")
        assert abs(np.degrees(forecast - frames[-1, 6])) < 1.0


def test_display_geometry_and_chapters():
    vertices = np.array(position([0, 0, 0]))
    assert np.ptp(vertices[:, 0]) == np.ptp(vertices[:, 1]) == 120
    assert abs(vertices[0, 1] + 40.7142857) < 0.00001
    assert timing(0) == (0, 0)
    assert timing(5.0) == (0, 140)
    assert timing(6.0) == (1, 0)
    assert timing(11.5) == (1, 140)
    assert timing(LENGTH) == (2, 140)
    assert all(0 <= timing(i / 30)[1] <= 140 for i in range(round(LENGTH * 30)))
