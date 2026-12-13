"""The offline literature index must expose its sampling boundaries."""

import json
import zipfile
from types import SimpleNamespace

import pytest

from tools import jepa_index as index
from tools.jepa_queries import validate


def test_search_paths_and_versions(tmp_path):
    items = [
        ("2001.11111", "Other project", "A benchmark for AdaJEPA planning."),
        ("2001.11112", "A joint-embedding predictive model", ""),
        ("2001.11113", "A linked reference", ""),
        ("2001.11114", "Irrelevant", ""),
    ]
    rows = [
        dict(
            id=i,
            title=title,
            abstract=description,
            categories="cs.RO cs.LG",
            versions=[
                dict(version="v1", created="Fri, 10 Jan 2020 23:00:00 -0400"),
                dict(version="v2", created="Tue, 14 Jan 2020 09:00:00 -0400"),
            ],
        )
        for i, title, description in items
    ]
    path = tmp_path / "index.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(index.SNAPSHOT, index.encoded(rows))
    n, papers, left = index.scan(path, {"a": ["2001.11113", "2001.11115"], "b": ["2001.11113"]})
    assert n == 4 and [r["match"] for r in papers] == ["linked", "title", "abstract"]
    assert left == ["2001.11115"] and papers[0]["sources"] == ["a", "b"]
    assert papers[0]["date"] == "2020-01-11"
    a = SimpleNamespace(only="papers", titles=False, topic=["planning"], terms=["bench"])
    # The query uses the public metadata. Abstract text is excluded.
    assert not list(index.search(papers, [], a))
    a.terms = ["project"]
    assert list(index.search(papers, [], a))[0].endswith("/2001.11111v2")
    a.titles = True
    assert not list(index.search(papers, [], a))


def test_public_metadata_partitions():
    record = dict(
        until="2007-01-03",
        forks=[3],
        queries={
            "A is:public": [
                ["2007-01-01", "2007-01-01", 2, [1, 2]],
                ["2007-01-02", "2007-01-03", 2, [3]],
            ],
            "B is:public": [["2007-01-01", "2007-01-03", 2, [1, 4]]],
        },
    )
    result = validate(record)
    assert (result["distinct"], result["nonforks"], result["summed_row_gap"]) == (4, 3, 1)
    assert result["mismatches"] == {"A is:public": [4, 3]}
    record["queries"]["A is:public"][1][0] = "2007-01-03"
    with pytest.raises(ValueError, match="Gap"):
        validate(record)


def test_references_point_to_known_revisions():
    papers = index.check()
    repos = index.projects(papers)
    docs = "\n".join(p.read_text() for p in index.ROOT.glob("*.md"))
    papers += index.lines(index.ROOT / "neighbors.jsonl")
    import re

    version = {r["id"] + r["version"] for r in papers}
    prefixes = {r["name"] + "/" + r["commit"]: r for r in repos}
    for ref in re.findall(r"\]\(https://arxiv.org/abs/([^)]*)\)", docs):
        assert ref in version
    for name, kind, rev, f in re.findall(
        r"\]\(https://github.com/([^/]+/[^/]+)/(tree|blob)/([a-f0-9]{40})([^)]*)\)", docs
    ):
        row = prefixes[name + "/" + rev]
        if kind == "blob":
            assert f.split("#")[0][1:] in row["files"] or f == "/" + row["readme"]
    assert json.loads((index.ROOT / "screen.json").read_text())["projects_with_files"] > 0


def test_readme_scope_and_citations():
    from tools import jepa_readmes as survey

    valid = survey.verify()
    records = survey.lines(survey.SOURCES)
    assert len(valid) < len(records)
    assert {40, 64} == {len(v["blob"]) for v in valid}
    extras = survey.lines(survey.NEIGHBORS)
    known = {r["id"] for r in index.check()}
    assert {r["id"] for r in extras} == survey.links(valid) - known
    assert all(r["match"] == "linked" for r in extras)
    x = valid[0]
    receipt = {"forks": [], "queries": {"A": [[0, 1, 1, [x["id"]]]]}}
    assert list(survey.available([x], receipt)) == [x]
    with pytest.raises(ValueError):
        list(survey.available([x, x], receipt))
    receipt["forks"] = [x["id"]]
    with pytest.raises(ValueError):
        list(survey.available([x], receipt))


def test_readme_rule_is_literal_and_deduplicates():
    from tools.jepa_readmes import extract

    q = "JEPA world model, control, friction. https://arxiv.org/abs/1234.56789v2"
    tags, refs = extract(q + " " + q.replace("/abs/", "/pdf/"))
    assert tags == ["action", "grip", "jepa", "model"]
    assert refs == ["1234.56789"]
    assert extract("Jepara")[0] == []
