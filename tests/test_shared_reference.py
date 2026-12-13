"""Audit task identities and parameter counting for the E5 comparison."""

from copy import deepcopy

import pytest

from experiments.shared.peer_size import PATH, parse
from experiments.shared.published import DETAIL, FIRST, grades, main
from experiments.shared.transcript import read


def test_joint_reference():
    main(None, False)
    result = read(DETAIL)
    assert result["panels"]["cold"]["pooled"]["all"]["solved"] == 492
    assert result["panels"]["official"]["pooled"]["all"]["solved"] == 3283
    bad = FIRST.read_text().replace("cold,tworoom,42,", "cold,tworoom,0,", 1)
    with pytest.raises(ValueError):
        grades(bad)


def test_count_shared_once():
    records = read(PATH)
    methods = read(DETAIL)["policies"]
    result = parse(records["components"], methods)
    assert result == records["summary"]
    assert all(x["distinct"] == 65726012 for x in result.values())
    bad = deepcopy(records["components"])
    bad["0"]["cube"]["projector"]["sha256"] = "different"
    with pytest.raises(ValueError):
        parse(bad, methods)
