"""Mechanism studies keep the three fits of each task in the same bootstrap unit."""

import inspect
import json
import shutil

import numpy as np
import pytest

from fiber.pro.policy import Policy
from tools import check_ablations as analysis
from tools.check_pro import ROOT, read


def test_original_development_defaults_match_registered_values():
    lock = read(ROOT / "benchmarks/pusht-pro/lock.json")
    defaults = inspect.signature(Policy.__init__).parameters
    assert defaults["path"].default == lock["models"][0]["path"]
    for pair in lock["options"].split(","):
        key, value = pair.split("=")
        assert defaults[key].default == float(value)


def test_records_distinguish_dev_arms():
    observations = analysis.observations()
    assert set(observations) == set(analysis.ARMS)
    assert all(x.shape == (3, 500) for x in observations.values())
    assert len({x.tobytes() for x in observations.values()}) == 5


def test_detect_seed_or_checkpoint_swap(tmp_path):
    dest = tmp_path / "benchmarks/pusht-pro"
    shutil.copytree(ROOT / "benchmarks/pusht-pro", dest)
    (tmp_path / "fiber/pro").mkdir(parents=True)
    shutil.copy(ROOT / "fiber/pro/policy.py", tmp_path / "fiber/pro")
    metadata = dest / "controls/dev/static0_receipt.json"
    row = read(metadata)
    row["agent"]["match"] = False
    metadata.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="checkpoint"):
        analysis.observations(tmp_path)


def test_misses_and_deadlines():
    m = analysis.outcomes(np.array([[-1, 25, 26, 300]]))
    assert m["solved"].tolist() == [[0, 1, 1, 1]]
    assert m["within_25"].tolist() == [[0, 1, 0, 0]]
    assert m["commands"].tolist() == [[300, 25, 26, 300]]


def test_counterbalancing_fits_stay_together(monkeypatch):
    monkeypatch.setattr(analysis, "DRAWS", 101)
    different = analysis.outcomes(np.array([[20, 30], [30, 20], [20, 30]]))
    swapped = analysis.outcomes(np.array([[30, 20], [20, 30], [20, 30]]))
    effect = analysis.paired(different, swapped)
    assert effect["within_25"]["ci95"] == [0.0, 0.0]
    assert effect["commands"]["ci95"] == [0.0, 0.0]
