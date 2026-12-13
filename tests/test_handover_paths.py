from pathlib import Path

import pytest

from experiments.tempo.handover import FOLDER
from experiments.tempo.handover_audit import export


def test_outcome_export_is_exclusive(tmp_path: Path):
    p = tmp_path / "study"
    p.mkdir()
    (p / "cases.csv").write_text("initial")
    with pytest.raises(FileExistsError):
        export(p, "outcome", {})
    assert (p / "cases.csv").read_text() == "initial"
    export(p / "new", "outcome", {})
    assert (p / "new/outcomes.csv").read_text() == "outcome"
    assert not (p / "new/cases.csv").exists()


def test_registered_and_output_files_are_distinct():
    assert (FOLDER / "cases.csv").read_text().startswith("pair,task,start_p_x")
    assert (FOLDER / "outcomes.csv").read_text().startswith("fit,pair,policy,start")
