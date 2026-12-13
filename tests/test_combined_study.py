"""Regression cases for the single-checkpoint interface and independent evaluator."""

import csv
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.performance import combined as timing
from experiments.shared import combined_lock as design
from experiments.shared import combined_panels as panels
from experiments.shared import combined_report as report
from experiments.shared import combined_stream as stream
from experiments.shared.combined_report import comparison
from experiments.shared.transcript import DOCS, read, sha
from fiber.combined import Session
from fiber.combined_graph import PHASES, TenGraph


def test_stream_capture_and_timing_agree_with_release():
    hashes = [sha(v.tobytes()) for v in stream.frames()]
    checkpoint = read(DOCS / "hindsight/fits.json")["weights"][str(stream.WEIGHT)]
    records = read(design.HOME / "acceleration.json")
    assert len(records) == 2
    for step, test in zip(design.STEPS, records, strict=True):
        assert test["interval"] == step and test["calls"] * step == 210
        assert test["input_hashes"] == hashes and test["search"] == design.choices()["search"]
        assert test["weights"] == checkpoint["ckpt"]
        assert test["eager"] == test["accelerated"] and not test["different"]
        assert test["maximum"] == 0 and len(test["phases"]) == (10 if step == 5 else 21)
    data = list(timing.audited(["apple"]))
    assert len(data) == 32 and sum(v["calls"] for v in data) == 3200
    assert len({v["source"] for v in data}) == 16


def test_fixed_grid_and_both_possible_control_arms():
    for k in ("steered", "trained"):
        select = dict(uncorrected=k)
        cells = list(design.grid(select))
        assert len(set(cells)) == 102
        assert sum(design.SIZES[p] for p, _, _, _ in cells) == 135168
        tests = list(design.contrasts(select))
        assert len(tests) == 22
        for t, p, a, b, d, _ in tests:
            assert d <= panels.BUDGET[p]
            for s in design.FITS:
                assert (p, t, a, s) in cells and (p, t, b, s) in cells
        assert all("combined" in design.arms(p, select) for p in panels.PANELS)


def test_all_contrasts_from_small_synthetic_ledger(monkeypatch):
    """Exercise the full analysis before seeing a single evaluation observation."""
    selected = {"uncorrected": "trained"}
    grid = list(design.grid(selected))
    n = 32
    sizes = {p: n for p in panels.PANELS}

    def identity(panel, i):
        groups = 4 if panel in panels.PANELS[:4] else 2
        return 2 * i, i, 0, str(i // (n // groups))

    monkeypatch.setattr(report, "identity", identity)
    monkeypatch.setattr(report, "SIZES", sizes)
    monkeypatch.setattr(report, "TOTAL", n * len(grid))
    fake = io.StringIO()
    writer = csv.writer(fake, lineterminator="\n")
    writer.writerow(report.HEADER)
    for p, t, k, s in grid:
        for i in range(n):
            c = 0 if k == "earlier" and i % 2 else 25 if k == "combined" else 26
            writer.writerow((*report.fields(p, t, k, s, i), c, "00" * 32, "ff" * 32))
    study = dict(selected=selected, tests=list(design.contrasts(selected)))
    result = report.analyze(fake.getvalue(), study, "fake", reps=100)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert len(result["comparisons"]) == 22
    for a in (0, 11):
        assert result["comparisons"][a]["pp"] == 100
        assert result["comparisons"][a + 1]["pp"] == 50
    assert result["panels"]["coupled"]["10"]["combined"]["solved"] == n * 3
    assert result["distinct_cases"] == n * 5
    with pytest.raises((StopIteration, ValueError)):
        report.decode(fake.getvalue().rsplit("\n", 2)[0], selected)


def test_perfect_sample_cannot_rule_out_one_percent_loss():
    n = 512
    a = np.full((n, 3), 20)
    groups = list(np.split(np.arange(n), 8))
    result = comparison(a, a, 25, -2, groups, np.random.default_rng(5308), 22, 1000)
    assert result["adjusted"] == [0.0, 0.0] and result["above_margin"]
    assert 1 < result["zero_loss_upper"] < 2
    small = comparison(a[:64], a[:64], 25, -2, groups[:1], np.random.default_rng(5308), 22, 1000)
    assert not small["above_margin"] and small["zero_loss_upper"] > 2


def test_case_bootstrap_respects_whole_training_repeats():
    a = np.full((8, 3), 8)
    b = np.full((8, 3), 27)
    b[4:] = 20
    result = comparison(
        a, b, 25, 0, [np.arange(4), np.arange(4, 8)], np.random.default_rng(402), 22, 500
    )
    assert result["wins"] == 12 and result["losses"] == 0 and result["adjusted"] == [50.0, 50.0]
    with pytest.raises(ValueError, match="Sampling units"):
        comparison(
            a, b, 25, 0, [np.arange(5), np.arange(4, 8)], np.random.default_rng(402), 22, 500
        )


def test_separate_effective_command_hash(monkeypatch):
    monkeypatch.setattr(panels, "identity", lambda p, i: (2 * i, i, 0, "turn"))
    u = np.array([[0.25, 0.5], [-0.1, 0.4]], dtype="<f4")
    r = dict(
        row=0,
        episode=0,
        start=0,
        actions=u.tolist(),
        success=True,
        first_hit=2,
        actions_sha256=sha(np.pad(u, ((0, 88), (0, 0))).tobytes()),
    )
    r["applied_sha256"] = sha(u.astype("<f8").tobytes())
    assert np.array_equal(panels.audit(r, "push", 0), u)
    with pytest.raises(ValueError, match="Effective actions"):
        panels.audit(r, "coupled", 0)
    r["actions"][0][0] += 1e-12
    with pytest.raises(ValueError, match="precision"):
        panels.audit(r, "push", 0)


@pytest.mark.parametrize("step", [5, 10])
def test_stream_only_passes_images_and_request_history(step):
    log = []

    def policy(obs, mem):
        assert set(vars(obs)) == {"current", "goal", "history", "replan"}
        assert obs.history.shape == (1, 5, 3)
        log.append((obs.replan, mem[0], obs.history[0, -1, 0]))
        u = np.arange(step, dtype=np.float32) / 10
        return np.tile(u[None, :, None], (1, 1, 3)), [101]

    model = SimpleNamespace(step=step, recurrent=policy)
    rgb = np.zeros((224, 224, 3), np.uint8)
    x, y = Session(model, rgb, 3), Session(model, rgb, 3)
    x.advance(rgb)[:] = 0
    x.advance(rgb)
    y.advance(rgb)
    assert log == [(False, None, 0), (True, 101, np.float32((step - 1) / 10)), (False, None, 0)]
    with pytest.raises(ValueError):
        Session(model, rgb, True)
    with pytest.raises(ValueError):
        x.advance(rgb.astype(float))


def test_captured_camera_clock_keeps_horizon_and_suffix():
    for t in range(0, 5000, 10):
        k = TenGraph.clock(t)
        assert k <= t and (k == t or k >= 50)
        assert k % 25 == t % 25
        assert TenGraph.length(k) == 5 * PHASES[t // 10 % len(PHASES)]
        expected = max(0, 5 * PHASES[(t // 10 - 1) % len(PHASES)] - 10) if t else 0
        assert TenGraph.carry_count(k) == expected
