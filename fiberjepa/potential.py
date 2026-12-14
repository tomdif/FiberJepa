"""A shared potential for increments of encoded observations.

Within a coordinate chart the same map is evaluated at both endpoints.
Subtraction makes path composition and reversal exact up to arithmetic.
Whether the learned increments correspond to the same physical effects
across different observations is an empirical question.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class Potential(nn.Module):
    """One function of the shared slots, with an optional nonlinear residual."""

    def __init__(self, width: int, axes: int = 2, hidden: int = 256):
        super().__init__()
        if (
            not all(type(t) is int for t in (width, axes, hidden))
            or min(width, axes) < 1
            or hidden < 0
        ):
            raise ValueError(
                "Positive feature and output sizes and a nonnegative hidden width required"
            )
        self.linear = nn.Linear(width, axes)
        self.correction = None
        if hidden:
            self.correction = nn.Sequential(
                nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, axes, bias=False)
            )

    def forward(self, summary: Tensor) -> Tensor:
        if (
            summary.ndim == 0
            or summary.size(-1) != self.linear.in_features
            or not summary.is_floating_point()
        ):
            raise ValueError("Use a floating vector of the configured width")
        y = self.linear(summary)
        if self.correction is not None:
            y = y + self.correction(summary)
        return y

    def between(self, start: Tensor, end: Tensor) -> Tensor:
        """Read a relative command in the same coordinates as absolute commands."""
        return self(end) - self(start)

    def rank(self, desired: Tensor, options: Tensor) -> Tensor:
        """Higher scores indicate closer vectors. No access to the sensor types."""
        if (
            options.ndim < 2
            or desired.ndim < 1
            or options.shape[-1] != self.linear.out_features
            or desired.shape[-1] != self.linear.out_features
        ):
            raise ValueError("Use the configured number of coordinates")
        return -(desired.unsqueeze(-2) - options).square().sum(-1)


def training_loss(
    vision: Tensor,
    action: Tensor,
    words: Tensor,
    speech: Tensor,
    motor_target: Tensor,
    verbal_target: Tensor,
    *,
    direct: bool = False,
):
    """Anchor a learned command to controls, then predict a change or equivalent cue.

    vision contains potential differences between two images. No position or
    image-coordinate supervision is consumed. Gradients reach both sides of
    each constraint. The direct control uses the same observed targets twice.
    """
    if (
        vision.shape != action.shape
        or action.shape != motor_target.shape
        or words.shape != speech.shape
        or words.shape != verbal_target.shape
        or any(t.ndim != 2 or not len(t) or t.size(-1) != action.size(-1) for t in (action, speech))
    ):
        raise ValueError("Pair physical transitions and verbal equivalents within each group")

    # A command can be blocked. Limit the influence of isolated large discrepancies.
    def cost(x, y):
        return torch.nn.functional.smooth_l1_loss(x, y, beta=0.1)

    components = torch.stack(
        (
            cost(action, motor_target),
            cost(vision, motor_target if direct else action),
            cost(words, verbal_target),
            cost(speech, verbal_target if direct else words),
        )
    )
    return components.mean(), components
