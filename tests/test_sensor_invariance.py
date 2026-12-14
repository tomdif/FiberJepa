"""Independent checks of the one-map agreement and speaker experiment."""

import numpy as np
import pytest

from experiments.multimodal import invariant_fit as fit
from experiments.multimodal.invariant_report import speaker_intervals


def test_penalties_have_no_intercept_and_equal_population_weight():
    rng = np.random.default_rng(20260417)
    dev = rng.normal(size=(3, 12, 5)) + np.arange(5)
    x = dev.reshape(-1, 5)
    y = np.tile(fit.hf.anchors(), (3, 1))
    voice = rng.normal(1.4, size=(29, 5))
    goal = rng.normal(size=(len(voice), 2))
    delta = {k: rng.normal(size=(i + 21, 5)) - 0.1 * i for i, k in enumerate(fit.MODES[1:-1])}
    d = {
        **fit.moments(voice, goal),
        **{"delta_" + k: fit.differences(v + 3.0, np.full_like(v, 3.0)) for k, v in delta.items()},
    }
    w, b = fit.solve(dev, d)
    ridge = np.sqrt(fit.hf.PENALTY * x.var(0).mean())
    for i, mode in enumerate(fit.MODES):
        features = [np.c_[x, np.ones(len(x))] / np.sqrt(len(x)), ridge * np.eye(5, 6)]
        targets = [y / np.sqrt(len(x)), np.zeros((5, 2))]
        if mode == "direct":
            features.append(np.c_[voice, np.ones(len(voice))] / np.sqrt(len(voice)))
            targets.append(goal / np.sqrt(len(voice)))
        elif mode != "base":
            v = delta[mode]
            features.append(np.c_[v, np.zeros(len(v))] / np.sqrt(len(v)))
            targets.append(np.zeros((len(v), 2)))
        reference = np.linalg.lstsq(np.vstack(features), np.vstack(targets), rcond=None)[0]
        np.testing.assert_allclose(reference, np.vstack((w[i], b[i])), atol=1e-9)


def test_displacing_the_partner_changes_the_cross_term():
    a = fit.hf.anchors()[:4].astype(float)
    np.testing.assert_array_equal(fit.differences(a, a), np.zeros((2, 2)))
    bad = np.roll(a, 1, axis=0)
    delta = fit.differences(a, bad)
    np.testing.assert_allclose(np.linalg.eigvalsh(delta), [1, 2])
    np.testing.assert_allclose(delta, fit.differences(a + 5, bad + 5))
    np.testing.assert_allclose(delta, fit.differences(bad, a))


def test_speaker_bootstrap_preserves_recording_weights_and_paired_signs():
    scores = np.array([[1.0, -1.0], [0.0, 0.0], [0.5, -0.5], [0.0, 0.0]])
    ids = np.array([9, 9, 9, 22])
    got = speaker_intervals(scores, ids, seed=7, draws=513)
    assert got[0]["mean"] == pytest.approx(0.375)
    assert got[1]["mean"] == pytest.approx(-0.375)
    np.testing.assert_allclose(got[0]["ci95"], [0, 0.5])
    np.testing.assert_allclose(got[1]["ci95"], [-0.5, 0])
    assert speaker_intervals(scores, np.zeros(4), draws=3)[0]["ci95"] == [0.375, 0.375]
