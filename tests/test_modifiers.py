"""The control bottleneck, intervention design, and matched training comparisons."""

import json
from collections import Counter

import numpy as np
import pytest
import torch

from experiments.multimodal import modifier_balance as balance
from experiments.multimodal import modifier_phrases as words
from experiments.multimodal import modifier_room as room
from experiments.multimodal import speech_world
from experiments.multimodal.modifier_agent import tool
from experiments.multimodal.modifier_fit import objective, schedule
from fiberjepa.forecast import _unique
from fiberjepa.modifier import Readout, codes
from fiberjepa.steer import apply
from fiberjepa.steering import DURATIONS, Edit, movement, routes, timed_commands


def test_equal_endpoint_and_different_acceleration_for_all_routes():
    reference = routes()
    np.testing.assert_array_equal(reference, speech_world.programs())
    for i, old in enumerate(reference):
        for j, n in enumerate(DURATIONS):
            metrics = []
            for k in (2 * j, 2 * j + 1):
                action = timed_commands(i, Edit.decode(k))
                assert action.shape == (n, 2)
                assert np.isfinite(action).all() and np.max(np.abs(action)) <= 1
                np.testing.assert_allclose(action.sum(0), old.sum(0), rtol=0, atol=2e-6)
                xy = np.concatenate((np.zeros((1, 2)), np.cumsum(action, axis=0)))
                side = 1 - int(np.argmax(np.abs(old.sum(0))))
                np.testing.assert_allclose(
                    xy[n // 4 : 3 * n // 4 + 1, side], 2 * old[0, side], atol=1e-6
                )
                metrics.append(movement(xy))
            assert metrics[1]["acceleration"] < metrics[0]["acceleration"]


def test_discrete_interventions_are_the_only_channel():
    for i in range(8):
        scores = np.eye(8)[i]
        for k, c in enumerate("ABCDEFG"):
            edit = Edit.from_dict(json.loads(json.dumps(tool(c))))
            assert edit.code == k and edit == Edit.decode(k)
            report = apply(scores, edit)
            assert report["route"] == i
            assert report["commands"] == apply(2 * scores - 3, Edit.decode(k))["commands"]
            assert report["ticks"] == (0 if k == 6 else DURATIONS[k // 2])
            assert (not report["commands"]) == (k == 6)


@pytest.mark.parametrize(
    "bad",
    [
        {"pace": "normal", "steady": 1},
        {"pace": "fast", "steady": "false"},
        {"pace": "fast", "steady": True, "goal": "left"},
        {"pace": "decline", "steady": True},
        {"pace": -1, "steady": False},
        {"pace": "hurry"},
        None,
        [1, 2],
    ],
)
def test_invalid_edits_are_rejected(bad):
    with pytest.raises(ValueError):
        Edit.from_dict(bad)


def test_unknown_output_never_silently_selects_a_route():
    with pytest.raises(ValueError):
        json.loads('{"pace":"fast","pace":"normal","steady":true}', object_pairs_hook=_unique)
    with pytest.raises(ValueError):
        tool("A or B")
    with pytest.raises(ValueError):
        apply(np.full(8, np.nan), Edit.decode(2))
    with pytest.raises(ValueError):
        timed_commands(-1, Edit.decode(6))
    with pytest.raises(ValueError):
        codes(torch.full((1, 6), float("inf")))
    with pytest.raises(ValueError):
        movement(np.ones((1, 2)))


def test_words_voices_matched_lengths_and_held_out_forms():
    base = words.phrases()
    new = balance.extras()
    assert new == balance.extras()
    assert len(new) == 1680
    old = {balance.normalize(t) for r in base.values() for t, _ in r}
    generated = {balance.normalize(t) for t, _ in new}
    assert len(generated) == len(new) and not generated & old
    for k in (0, 2, 4):
        counts = [Counter(len(t.split()) for t, n in new if n == i) for i in (k, k + 1)]
        assert counts[0] == counts[1]
    assert {"go slower", "hurry up", "be steady, but not too slow"} <= {t for t, _ in base["test"]}
    for rows in base.values():
        assert all(len(t.encode()) <= 96 for t, _ in rows)


def test_same_phrases_and_allowed_voices_for_each_training_arm():
    states = [torch.Generator().manual_seed(92) for _ in range(3)]
    for _ in range(20):
        (i, x), (j, y), (k, z) = [
            schedule(g, 1680, 4, arm)
            for g, arm in zip(states, ("both", "voice", "writing"), strict=True)
        ]
        assert torch.equal(i, j) and torch.equal(i, k) and torch.equal(i[:48], i[48:])
        assert not x[:48].any() and x[48:].min() > 0
        assert torch.equal(y[48:], x[48:]) and (y[:48] != y[48:]).all()
        assert 1 <= y.min() and y.max() <= 4 and not z.any()


def test_single_sensor_probe_handles_padding_and_no_move_batch():
    head = Readout("patches").eval()
    features = torch.randn(3, 320)
    x = torch.randn(3, 7, 192)
    a, z = head(features, x)
    b, _ = head(features, torch.cat((x, torch.zeros_like(x)), 1))
    torch.testing.assert_close(a, b)
    loss = objective(a, z, torch.full((3,), 6), False)
    assert loss.isfinite()
    loss.backward()
    assert all(p.grad.isfinite().all() for p in head.parameters() if p.grad is not None)
    assert sum(p.numel() for p in head.parameters()) == 145030


def test_independent_balanced_starts_and_counterfactual_camera():
    used = {tuple(case[2]) for key in speech_world.COUNT for case in speech_world.design(key)}
    for part, count in room.COUNT.items():
        cases = room.design(part)
        assert len(cases) == count
        starts = {tuple(case[2]) for case in cases}
        assert len(starts) == count and not starts & used
        used |= starts
        assert set(Counter((a, s) for a, s, *_ in cases).values()) == {count // 4}
        targets, cross = room.targets(cases)
        assert targets.shape == (count, 2, 2) and (cross.sum(-1) == 1).all()
        scores = np.random.default_rng(1).normal(size=(count, 2, 2, 8))
        ids = room.choices(cases, scores)
        np.testing.assert_array_equal(ids[:, 0], ids[:, 1, ::-1])


def test_joint_rate_counts_each_phrase_and_world_once():
    from experiments.multimodal.modifier_report import language, strata

    y = np.repeat(np.arange(7), 2)
    x = np.tile(y, (4, 1))
    x[0, 1] = 4
    x[:, 3] = 6
    x[0, -1] = 0
    hit = np.ones((8, 6))
    hit[:4, 1] = 0
    ws = strata(y, 456, 100)
    wg = strata(np.arange(8) % 4, 478, 100)
    d = language(x, y, hit, ws, wg)
    assert d["correct"] == 50
    assert d["accepted_in_error"] == 1 and d["declined_in_error"] == 4
    assert np.isclose(d["joint"]["estimate"], (12 - 0.25 - 1 - 0.5) / 12)
    np.testing.assert_allclose(ws.reshape(100, 7, 2).sum(-1), 1 / 7)
    np.testing.assert_allclose(wg.reshape(100, 2, 4).sum(1), 0.25)


def test_rms_uses_executed_movements_and_includes_stop():
    z = movement(np.array([[0.0, 3.0], [2.0, 3.0], [4.0, 3.0], [6.0, 3.0]]))
    assert z["speed"] == 2 and z["length"] == 6
    assert np.isclose(z["acceleration"], np.sqrt(2.0))


def test_seed_pairing_is_preserved_even_when_different_models_win():
    from experiments.multimodal import modifier_fit as f
    from experiments.multimodal.modifier_report import compare, strata

    y = np.arange(7)
    inputs = {name: np.tile(y, (5, 1)) for name in f.RECIPES}
    inputs[f.comparison("voice", f.SEEDS[0])][2, 2] = 1
    inputs[f.comparison("writing", f.SEEDS[1])][0, 3] = 1
    d = compare(inputs, y, strata(y, 1, 30))
    assert np.isclose(d["voice"]["delta"]["estimate"], 1 / (3 * 4 * 7))
    assert np.isclose(d["writing"]["delta"]["estimate"], 1 / (3 * 7))


def test_voice_dose_preserves_sentence_and_recording_order():
    from experiments.multimodal.modifier_exposure import schedule as extra

    def generator():
        return torch.Generator().manual_seed(37)

    idx, v = schedule(generator(), 1680, 4, "voice")
    for name in ("duplicate", "extra_voice", "add_writing"):
        q, u = extra(generator(), 1680, 4, name)
        assert torch.equal(q[:96], idx)
        if name == "duplicate":
            assert torch.equal(u[:48], u[48:]) and torch.equal(u[48:], v[48:])
        else:
            assert torch.equal(u[:96], v) and torch.equal(q[96:], idx[:48])
            assert torch.equal(
                u[96:], v[48:] if name == "extra_voice" else torch.zeros_like(v[48:])
            )
