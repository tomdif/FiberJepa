"""Audit tests with synthetic inputs. Never read outcomes from the registered panel."""

import numpy as np
import pytest

from experiments.tempo.analyze import COUNT, REGISTERED, prefix, shared_values, validate_trace
from experiments.tempo.design import ARMS, EXTRA, LOCK, SOURCES
from experiments.transfer.records import read, sha


def trace(n):
    data = dict(
        actions=(n, 2),
        pusher=(n, 2),
        velocity=(n, 2),
        pose=(n, 3),
        observation=(n, 6),
        goal=(6,),
        geometry=(11,),
        matrix=(3, 3),
    )
    data = {k: np.ones((COUNT, *shape), dtype=np.float32) for k, shape in data.items()}
    data["estimated"] = np.ones(COUNT, dtype=bool)
    data["brake"] = np.zeros((COUNT, n), dtype=bool)
    if n == 25:
        data["cost"] = np.ones((COUNT, n), dtype=np.float32)
    else:
        data["override"] = np.zeros((COUNT, n), dtype=bool)
    return data


def test_registration_records_every_comparison():
    spec = read(LOCK)
    assert sha(LOCK) == REGISTERED
    assert spec["files"] == {str(f): sha(f) for f in SOURCES}
    assert spec["arms"] == list(ARMS) and set(spec["extra"]) == set(EXTRA)
    assert len(spec["models"]) == 21


def test_renewal_permits_only_post_deadline_changes():
    short, long = trace(25), trace(100)
    validate_trace("tempo", short)
    validate_trace("renew", long)
    long["actions"][8, 16, 0] = 0
    prefix("renew", short, long)
    with pytest.raises(ValueError, match="prefix changed"):
        prefix("tempo_resume", short, long)
    long["actions"][8, 15, 0] = 0
    with pytest.raises(ValueError, match="prefix changed"):
        prefix("renew", short, long)


def test_corner_rule_switches_only_in_recovery():
    short, long = trace(25), trace(100)
    long["override"][5, 16] = True
    prefix("recovery", short, long)
    with pytest.raises(ValueError, match="Unexpected override"):
        prefix("renew", short, long)
    long["override"][5, 15] = True
    with pytest.raises(ValueError, match="during shared"):
        prefix("recovery", short, long)


def test_rejects_changed_random_stream_and_observations():
    shared = {}
    record = dict(raw=dict(start="s", goal="g", rng_before="r0", rng_after="r1"), processed={})
    continuation = dict(raw=dict(rng_before="r0", rng_after="r1", rng_end="r2"), processed={})
    shared_values(shared, record, trace(25), "tempo")
    shared_values(shared, continuation, trace(100), "renew")
    continuation["raw"]["rng_end"] = "other"
    with pytest.raises(ValueError, match="different rng_end"):
        shared_values(shared, continuation, trace(100), "recovery")
    bad = trace(25)
    bad["goal"][32, 2] = 0
    with pytest.raises(ValueError, match="changed new"):
        shared_values(shared, record, bad, "clock")
    bad["actions"][0, -1, 1] = 1.1
    with pytest.raises(ValueError, match="out of range"):
        validate_trace("tempo", bad)
