"""Reconcile the public CPU transcripts to all 150 native Cube grades."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tools.reproduce_cube import SEEDS, summarize

ROOT = Path("benchmarks/hjepa")


@pytest.mark.parametrize("seed,matches", list(zip(SEEDS, (43, 42, 45), strict=True)))
def test_cpu_transcripts(seed, matches):
    entry = json.loads((ROOT / "cpu" / f"cube-cpu-{seed}.json").read_bytes())
    recorded = json.loads((ROOT / "native.json").read_bytes())["cube"][str(seed)]
    result = entry["result"]
    with (ROOT / "native.csv").open() as f:
        ref = [
            row
            for row in csv.DictReader(f)
            if row["task"] == "cube" and int(row["training_seed"]) == seed
        ]
    assert entry["seed"] == seed and result["task"] == "cube"
    assert result["task_file_sha256"] == recorded["task_file_sha256"]
    assert result["policy"] == {**recorded["policy"], "device": "cpu"}
    assert result["budget"] == 30 and result["commit"] == 10 and result["batch"] == 5
    rows = result["outcomes"]
    summary = summarize(rows, ref)
    assert entry["summary"] == summary
    assert summary["solved"] == summary["recorded"] == summary["same_outcomes"] == 50
    assert summary["same_first"] == matches
    assert all(abs(a["here"] - a["recorded"]) == 1 for a in summary["changed_steps"])
    for trial in rows:
        n = trial["first_hit"]
        controls = np.zeros((30, 5), dtype="<f4")
        a = np.asarray(trial["actions"], dtype="<f4")
        assert a.shape == (n, 5) and np.max(np.abs(a)) <= 1
        controls[:n] = a
        assert hashlib.sha256(controls.tobytes()).hexdigest() == trial["actions_sha256"]
    with pytest.raises(ValueError, match="Different evaluation inputs"):
        summarize([dict(rows[0], start=-1), *rows[1:]], ref)
