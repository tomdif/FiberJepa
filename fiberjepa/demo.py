"""A tiny, deterministic experiment using the same response fit as the research code."""

from __future__ import annotations

import numpy as np
import torch

from fiber.anchor import Fiber, fit_kernel


def experiment(seed: int = 17) -> dict[str, object]:
    """Identify a delayed 2-D response from play and compare two constrained paths.

    The toy system has no contacts. A deflected path and a straight path reach
    the same endpoint under the fitted response. Every action remains in bounds.
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(-0.6, 0.6, size=(2048, 2))
    actual = np.array(
        [[[1.8, 0.06], [-0.04, 1.6]], [[0.37, 0.0], [0.0, 0.46]], [[0.12, 0.0], [0.0, 0.08]]]
    )
    delta = np.zeros_like(u)
    for lag, kernel in enumerate(actual):
        delta[lag:] += u[: len(u) - lag] @ kernel
    z = np.vstack([np.zeros(2), np.cumsum(delta, axis=0)])
    z[::41] += rng.normal(0.0, 0.9, size=z[::41].shape)
    estimated = fit_kernel(z, u, np.arange(2, len(u)))
    response = Fiber(estimated, horizon=16)
    history = torch.tensor([[0.25, 0.15], [0.32, -0.04]]).repeat(2, 1, 1)
    target = torch.tensor([12.0, 2.0])
    guesses = torch.zeros(2, response.h, 2)
    guesses[1, :, 1] = torch.linspace(0.55, -0.55, response.h)

    plans = response.project(guesses, target - response.offset(history))
    predicted = response.path(history, plans)
    observed = Fiber(actual, horizon=response.h).path(history, plans)
    middle = response.h // 2 - 1
    return {
        "seed": seed,
        "training_transitions": len(u),
        "goal": target.tolist(),
        "midpoint_separation": float((observed[0, middle] - observed[1, middle]).norm()),
        "predicted_endpoints": predicted[:, -1].tolist(),
        "observed_endpoints": observed[:, -1].tolist(),
        "max_prediction_error": float((predicted[:, -1] - target).norm(dim=-1).max()),
        "max_endpoint_error": float((observed[:, -1] - target).norm(dim=-1).max()),
        "max_abs_action": float(plans.abs().max()),
    }
