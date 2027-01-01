"""Tests for zero-gradient CausalRLS and exact-regret BayesianMixtureGuard."""

from __future__ import annotations

import numpy as np

from fiberjepa.online_guard import BayesianMixtureGuard, CausalRLS, DelayedCausalBuffer


def test_causal_rls_exact_solution_and_forgetting():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 5))
    w_true = rng.normal(size=(5, 2))
    y = x @ w_true

    rls = CausalRLS(5, 2, ridge=1e-4, forgetting=1.0)
    rls.update_batch(x[:100], y[:100])
    rls.update_batch(x[100:], y[100:])
    assert np.allclose(rls.W, w_true, atol=1e-3)

    # Regime shift: forgetting RLS adapts cleanly
    w_new = -w_true
    x2 = rng.normal(size=(300, 5))
    y2 = x2 @ w_new
    rls_f = CausalRLS(5, 2, ridge=0.1, forgetting=0.96)
    rls_f.update_batch(x, y)
    rls_f.update_batch(x2, y2)
    err = np.mean((rls_f.predict(x2[-20:]) - y2[-20:]) ** 2)
    assert err < 1e-3


def test_bayesian_mixture_guard_tracks_best_and_switches():
    rng = np.random.default_rng(1)
    guard = BayesianMixtureGuard(3, eta=0.5, share=0.02)
    # Regime 1: expert 0 is exact, experts 1 & 2 are noisy
    for _ in range(80):
        y = rng.normal(size=(4,))
        preds = np.stack([y, y + rng.normal(scale=1.5, size=(4,)), np.zeros(4)])
        guard.update(preds, y)
    assert guard.weights[0] > 0.85

    # Regime 2: expert 2 becomes exact; fixed-share guard switches rapidly
    for _ in range(80):
        y = rng.normal(size=(4,))
        preds = np.stack([y + rng.normal(scale=1.5, size=(4,)), np.zeros(4), y])
        guard.update(preds, y)
    assert guard.weights[2] > 0.85


def test_delayed_causal_buffer_zero_leakage():
    buf = DelayedCausalBuffer()
    buf.push(10, np.ones(3), np.ones(2))
    buf.push(15, np.ones(3) * 2, np.ones(2) * 2)
    assert buf.release(9) == []
    got = buf.release(10)
    assert len(got) == 1 and got[0].available_at == 10
    assert buf.release(14) == []
    got2 = buf.release(15)
    assert len(got2) == 1 and got2[0].available_at == 15
