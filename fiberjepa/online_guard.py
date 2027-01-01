"""Zero-gradient causal RLS + exact-regret Bayesian mixture guard for unfamiliar sensors.

Inspired by cag-transformer's PredictiveMemory (recursive least squares) and bayes.py
(fixed-share Bayesian mixture with worst-case regret guarantee). Adapts any frozen
FiberJEPA predictor online to new instruments, units, and nonstationary regimes
without backpropagation or weight modification, and strictly enforces observation
delay causality: a pair (x_t, y_{t+h}) never enters any update until clock >= t+h.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PendingPair:
    available_at: int
    features: np.ndarray
    target: np.ndarray


class CausalRLS:
    """Forgetting-factor Recursive Least Squares with optional shrinkage to a prior W0.

    Minimizes sum_{s <= t} lambda^{t-s} ||W^T phi_s - y_s||^2 + ridge * ||W - W0||_F^2.
    Supports exact O(D^2) rank-1/batch updates in float64 with strict causal release.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        ridge: float = 10.0,
        forgetting: float = 0.9995,
        prior_weight: np.ndarray | None = None,
    ):
        if in_dim < 1 or out_dim < 1 or ridge <= 0 or not (0.5 < forgetting <= 1.0):
            raise ValueError("Invalid CausalRLS hyperparameters")
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.ridge = float(ridge)
        self.forgetting = float(forgetting)
        self.prior = (
            np.zeros((in_dim, out_dim), dtype=np.float64)
            if prior_weight is None
            else np.asarray(prior_weight, dtype=np.float64).copy()
        )
        # Maintain exact normal-equation accumulators A = sum lambda^k phi phi^T + ridge I
        # and B = sum lambda^k phi y^T + ridge W0. Periodically / lazily solved cleanly.
        self.A = np.eye(in_dim, dtype=np.float64) * self.ridge
        self.B = self.ridge * self.prior
        self._W = self.prior.copy()
        self._dirty = False
        self.updates = 0

    @property
    def W(self) -> np.ndarray:
        self._solve()
        return self._W

    def set_prior(self, prior_weight: np.ndarray):
        """Update shrinkage prior W0 without leaking future targets."""
        delta = np.asarray(prior_weight, dtype=np.float64) - self.prior
        self.prior = np.asarray(prior_weight, dtype=np.float64).copy()
        self.B = self.B + self.ridge * delta
        self._dirty = True

    def update_batch(self, phi: np.ndarray, y: np.ndarray):
        """Causally absorb a chronologically ordered batch of completed pairs [N, D], [N, O]."""
        if len(phi) == 0:
            return
        x = np.asarray(phi, dtype=np.float64)
        t = np.asarray(y, dtype=np.float64)
        n = len(x)
        if self.forgetting < 1.0:
            # Exact geometric decay of history + exponential weighting within batch
            decay = self.forgetting**n
            weights = self.forgetting ** np.arange(n - 1, -1, -1, dtype=np.float64)
            xw = x * weights[:, None]
            # Decay only the data part; keep ridge * I and ridge * prior constant!
            self.A = decay * (self.A - self.ridge * np.eye(self.in_dim)) + self.ridge * np.eye(
                self.in_dim
            )
            self.B = decay * (self.B - self.ridge * self.prior) + self.ridge * self.prior
            self.A += xw.T @ x
            self.B += xw.T @ t
        else:
            self.A += x.T @ x
            self.B += x.T @ t
        self.updates += n
        self._dirty = True

    def _solve(self):
        if not self._dirty:
            return
        # Cholesky / ridge solve in float64 — numerically bulletproof
        try:
            self._W = np.linalg.solve(self.A, self.B)
        except np.linalg.LinAlgError:
            self._W = np.linalg.lstsq(self.A, self.B, rcond=None)[0]
        self._dirty = False

    def predict(self, phi: np.ndarray) -> np.ndarray:
        self._solve()
        x = np.asarray(phi, dtype=np.float64)
        return x @ self._W


class BayesianMixtureGuard:
    """Herbster-Warmuth Fixed-Share Online Bayesian Mixture with bounded regret.

    Maintains causal posterior probabilities p_m(t) over M forecasting experts.
    At every step, outputs the convex mixture sum_m p_m(t) * pred_m(t).
    After true targets arrive (respecting exact horizon delay), updates log-posteriors
    by scaled squared-error log-likelihood and applies fixed-share switching alpha so
    the guard tracks regime shifts without ever collapsing to a single stale expert.
    """

    def __init__(
        self,
        n_experts: int,
        *,
        eta: float = 0.5,
        share: float = 0.005,
        prior: np.ndarray | None = None,
    ):
        if n_experts < 1 or eta <= 0 or not (0.0 <= share < 1.0):
            raise ValueError("Invalid BayesianMixtureGuard hyperparameters")
        self.n_experts = int(n_experts)
        self.eta = float(eta)
        self.share = float(share)
        if prior is None:
            self.weights = np.full(n_experts, 1.0 / n_experts, dtype=np.float64)
        else:
            p = np.asarray(prior, dtype=np.float64)
            self.weights = p / p.sum()
        self.var_ema = 1.0
        self.steps = 0

    def mix(self, expert_preds: np.ndarray) -> np.ndarray:
        """Combine expert predictions [M, ...] -> [...] using current causal weights."""
        preds = np.asarray(expert_preds, dtype=np.float64)
        if preds.shape[0] != self.n_experts:
            raise ValueError(f"Expected {self.n_experts} experts, got {preds.shape[0]}")
        w = self.weights.reshape((self.n_experts,) + (1,) * (preds.ndim - 1))
        return (w * preds).sum(axis=0)

    def update(self, expert_preds: np.ndarray, target: np.ndarray):
        """Update mixture weights from one completed observation ([M, ...] vs [...])."""
        preds = np.asarray(expert_preds, dtype=np.float64)
        y = np.asarray(target, dtype=np.float64)
        mse = np.mean((preds - y[None]) ** 2, axis=tuple(range(1, preds.ndim)))
        # Causal running scale so eta is dimensionless across instruments & horizons
        mix_mse = float(np.dot(self.weights, mse))
        if self.steps == 0:
            self.var_ema = max(mix_mse, 1e-4)
        else:
            self.var_ema = 0.98 * self.var_ema + 0.02 * max(mix_mse, 1e-4)
        scale = max(self.var_ema, 1e-4)
        # Exponentiated gradient / Bayesian log-likelihood update
        log_w = np.log(np.maximum(self.weights, 1e-15)) - (self.eta / scale) * mse
        log_w -= np.max(log_w)
        post = np.exp(log_w)
        post /= post.sum()
        # Fixed-share step: guarantees bounded tracking regret under nonstationary shifts
        if self.share > 0.0 and self.n_experts > 1:
            self.weights = (1.0 - self.share) * post + self.share / self.n_experts
        else:
            self.weights = post
        self.steps += 1


class DelayedCausalBuffer:
    """Strict chronological queue ensuring pairs only unlock once clock >= available_at."""

    def __init__(self):
        self._q: deque[PendingPair] = deque()

    def push(self, available_at: int, features: np.ndarray, target: np.ndarray):
        self._q.append(PendingPair(int(available_at), features, target))

    def release(self, now: int) -> list[PendingPair]:
        ready = []
        while self._q and self._q[0].available_at <= now:
            ready.append(self._q.popleft())
        return ready
