"""Evidence stays checkable from a clone without datasets or a GPU."""

import ast
import json
import shutil
from pathlib import Path

import pytest

from fiberjepa.inference import PRO_DIGESTS
from tools.check_pro import ROOT, audit_run, check

RECORDS = ROOT / "benchmarks/pusht-pro"


def test_offline_receipts():
    check()
    registry = json.loads((RECORDS / "lock.json").read_text())
    assert [model["sha"] for model in registry["models"]] == list(PRO_DIGESTS.values())


def test_reject_changed_solution_step(tmp_path):
    folder = tmp_path / "test"
    shutil.copytree(RECORDS / "test", folder)
    audit = folder / "test0_audit.json"
    data = json.loads(audit.read_text())
    data["at"][12] = -1
    audit.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="misses"):
        audit_run(folder, "test0")


def test_reject_changed_grader_output(tmp_path):
    folder = tmp_path / "test"
    shutil.copytree(RECORDS / "test", folder)
    output = folder / "test42.jsonl"
    output.write_text(output.read_text() + "\n")
    with pytest.raises(ValueError, match="SHA-256"):
        audit_run(folder, "test42")


def test_direct_policy_imports_stay_outside_benchmark():
    # A small regression check. Process isolation is enforced by the official grader.
    locked = json.loads((RECORDS / "lock.json").read_text())
    for name in locked["code"]:
        if not name.startswith("fiber/"):
            continue
        tree = ast.parse((ROOT / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for item in node.names:
                    assert item.name.split(".")[0] != "jepa_dojo", name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "jepa_dojo", name


@pytest.mark.checkpoints
@pytest.mark.skipif(not Path("models/pro_0.pt").exists(), reason="download the checkpoints first")
def test_released_weights():
    check(weights=True)
