"""Bounded context for delayed observations, independent of sensor or task.

A support pair consists of one or more keys made at prediction time and a
value known only later. A value can be a change to a measurement or a target
embedding. The fit is an explicit part of inference and is kept separate
from the neural weights. No gradient updates or optimizer state are used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

Features = Sequence[Tensor]


def _matrix(x, n, device):
    if (
        not isinstance(x, Tensor)
        or x.ndim != 2
        or x.size(0) != n
        or x.size(1) < 1
        or x.device != device
        or not torch.is_floating_point(x)
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Each feature block must be a finite [rows, width] matrix")


def _clock(t):
    if type(t) is not int or not -(2**63) <= t < 2**63:
        raise ValueError("Use an integer timestamp in the same units as the support")


def _unit(x, center, rms):
    """Normalize each group as a block. Bound leverage outside the support."""
    z = (x.to(center.dtype) - center) / rms
    return z * (3.0 / z.norm(dim=-1, keepdim=True).clamp_min(3.0))


@dataclass(frozen=True)
class PairedContext:
    """A local readout for one question and one stream, based on observed pairs.

    Use integer acquisition times. 'available' must be the time at which
    the answer became observable, including delays. Never expose an outcome
    as a key for its own prediction. A new recording starts a new context.
    """

    latest: int
    pairs: int
    centers: tuple[Tensor, ...]
    scales: tuple[Tensor, ...]
    weight: Tensor
    bias: Tensor

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        keys: Features,
        values: Tensor,
        *,
        available: Tensor,
        at: int,
        capacity: int = 256,
        ridge: float = 0.02,
    ) -> PairedContext:
        """Solve ridge regression on the latest completed pairs, with a free intercept.

        Each item in keys has shape [samples, features]. Normalize the
        feature groups separately using only the retained pairs. Solve the
        smaller of the two positive-definite systems. The ridge coefficient
        multiplies squared weight norm in a mean squared loss.
        """
        _clock(at)
        if (
            type(capacity) is not int
            or capacity < 1
            or not isinstance(ridge, (float, int))
            or isinstance(ridge, bool)
            or not math.isfinite(ridge)
            or ridge < 1e-6
        ):
            raise ValueError("Positive capacity and regularization of at least 1e-6 required")
        if (
            not isinstance(available, Tensor)
            or available.dtype != torch.long
            or available.ndim != 1
            or available.numel() == 0
            or (available[1:] < available[:-1]).any()
            or available[-1] > at
        ):
            raise ValueError("Supply completed pairs in order of availability")
        n = len(available)
        device = available.device
        if isinstance(keys, Tensor) or not len(keys):
            raise ValueError("Provide one or more feature blocks")
        _matrix(values, n, device)
        for key in keys:
            _matrix(key, n, device)
        # Small solves use double precision where available, outside autocast.
        dtype = torch.float32 if device.type == "mps" else torch.float64
        with torch.autocast(device_type=device.type, enabled=False):
            blocks, centers, scales = [], [], []
            for key in keys:
                rows = key[-capacity:].to(dtype)
                center = rows.mean(0)
                scale = (rows - center).square().sum(-1).mean().sqrt().clamp_min(1e-4)
                centers.append(center)
                scales.append(scale)
                blocks.append(_unit(rows, center, scale))
            x = torch.cat(blocks, dim=-1)
            y = values[-capacity:].to(dtype)
            xm, ym = x.mean(0), y.mean(0)
            x, y = x - xm, y - ym
            primal = x.size(1) <= len(x)
            gram = x.T @ x if primal else x @ x.T
            gram.diagonal().add_(float(ridge) * len(x))
            factor = torch.linalg.cholesky(gram)
            weight = torch.cholesky_solve(x.T @ y if primal else y, factor)
            if not primal:
                weight = x.T @ weight
            bias = ym - xm @ weight
            if not (torch.isfinite(weight).all() and torch.isfinite(bias).all()):
                raise FloatingPointError("Nonfinite context")
        return cls(at, len(x), tuple(centers), tuple(scales), weight, bias)

    @torch.no_grad()
    def predict(self, keys: Features, *, at: int) -> Tensor:
        """Apply a fitted context to one or many subsequent requests."""
        _clock(at)
        if at < self.latest:
            raise ValueError("Cannot use a later fit to predict an earlier observation")
        if isinstance(keys, Tensor) or len(keys) != len(self.centers):
            raise ValueError("Changed feature set")
        if not isinstance(keys[0], Tensor) or keys[0].ndim != 2 or not len(keys[0]):
            raise ValueError("Expected a nonempty batch")
        with torch.autocast(device_type=self.weight.device.type, enabled=False):
            blocks = []
            for key, center, scale in zip(keys, self.centers, self.scales, strict=True):
                _matrix(key, len(keys[0]), self.weight.device)
                if key.size(-1) != center.numel():
                    raise ValueError("Changed feature width")
                blocks.append(_unit(key, center, scale))
            answer = (torch.cat(blocks, -1) @ self.weight + self.bias).float()
        if not torch.isfinite(answer).all():
            raise FloatingPointError("Nonfinite context prediction")
        return answer
