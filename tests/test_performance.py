"""Keep the live result pages synchronized with the original raw timers."""

from pathlib import Path

import pytest

from experiments.performance.catalog import main, measured, read, records


def test_computed_size_latency_and_rollout_unit():
    main()
    r = records()

    def get(task, model):
        return next(v for v in r if v["task"] == task and v["model"] == model)

    fiber = get("Cube", "Fiber")
    assert fiber["parameters"] == 2655791 and fiber["calls"] == 50
    assert (fiber["median_ms"], fiber["p95_ms"]) == pytest.approx((7.505697, 11.7524742))
    assert fiber["score"] == "150 / 150"
    assert get("PushT", "Fiber initial")["score"] == ""
    fast = get("RGB feedback", "Tempo, traced with brake skips")
    assert fast["calls"] == 3000 and fast["timed_unit"] == "1 command"
    assert round(fast["p95_ms"], 2) == 51.76


def test_reject_throughput_and_nonfinite_durations():
    kw = dict(
        suite="a",
        task="b",
        model="c",
        parameters=31,
        device="cpu",
        threads=1,
        unit="1 action",
        times=[1.0] * 20,
        source=__file__,
    )
    with pytest.raises(ValueError, match="throughput"):
        measured(**kw, batch=20)
    kw["times"][-1] = float("nan")
    with pytest.raises(ValueError, match="times"):
        measured(**kw)


def test_every_hjepa_size_matches_released_records():
    path = Path("benchmarks/hjepa")
    page = (path / "README.md").read_text()
    ref = read(path / "reference-runs.json")
    for task, v in read(path / "native.json").items():
        sizes = []
        for label in ("fiber", "hjepa", "lewm"):
            if label == "fiber":
                s = {m["policy"]["parameters"] for m in v.values()}
            else:
                s = {
                    m["release"]["parameters"]
                    for k, m in ref.items()
                    if k.startswith(f"references/{task}/{label}")
                }
            assert len(s) == 1
            sizes.append(f"{s.pop():,}")
        assert " | ".join(sizes) in page


def test_multitask_inputs_counts_and_memory_checks():
    r = records()
    shared = [row for row in r if row["suite"] == "One policy"]
    assert len(shared) == 152 and sum(v["calls"] for v in shared) == 19_000
    for machine in ("A100", "RTX PRO 6000"):
        graph = [
            row for row in shared if row["device"] == machine and row["model"] == "Unified graph"
        ]
        assert len(graph) == 8 and {v["parameters"] for v in graph} == {3_588_993}
        assert {row["calls"] for row in graph} == {50, 200}
    native = [v for v in r if v["suite"] == "H-JEPA tasks"]
    sparse = [v for v in native if v["model"].endswith(", ten commands")]
    assert sum(v["calls"] for v in native if v not in sparse) == 1250
    assert len(sparse) == 6 and sum(v["calls"] for v in sparse) == 300
    assert {v["timed_unit"] for v in sparse} == {"Fresh 10-command block"}
    for row in r:
        if row["suite"] == "H-JEPA tasks" and row["model"].startswith("Unified"):
            assert row["task"] != "AntMaze" and row["parameters"] == 3_588_993
    covered = next(v for v in r if v["model"] == "Fiber Covered")
    assert covered["parameters"] == 1_869_742 and covered["score"] == "150 / 150"
