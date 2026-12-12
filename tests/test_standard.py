"""A score must be traceable to exactly one first-hit observation per policy and row."""

import shutil

import pytest

from tools.check_standard import ROOT, check, load_table


def test_local_summary_matches_the_start_level_tables():
    check()


def test_changed_table_fails_even_if_total_would_be_unchanged(tmp_path):
    for source in ROOT.glob("*.csv"):
        shutil.copyfile(source, tmp_path / source.name)
    shutil.copyfile(ROOT / "summary.json", tmp_path / "summary.json")
    target = tmp_path / "native.csv"
    rows = target.read_text().splitlines()
    rows[1], rows[2] = rows[2], rows[1]
    target.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="row order"):
        load_table(tmp_path, "native")


def test_one_row_per_prospective_episode():
    grouped = load_table(ROOT, "prospective")
    group = grouped["pusht", 42]
    assert len({row["episode"] for row in group}) == len(group)
    failures = [row for row in group if row["covered_s0"] == 0]
    assert len(failures) == 1 and failures[0]["row"] == 631357
