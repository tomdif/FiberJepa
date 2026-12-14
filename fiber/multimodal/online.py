"""Bounded observation windows for a moving clock, using one trained encoder.

The features of an image, text or audio block can be reused when its age
changes. Its time embedding, its attention weights and all scene slots must
be recomputed. Numeric differences also change when a window drops its first
reading. Rebuild these from the retained measurements on each read.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from numbers import Real
from typing import NamedTuple

import torch
from torch import Tensor

from .model import FiberJEPA
from .signals import NUMERIC, STREAMS, Context, Memory, Signal, parse


class _Event(NamedTuple):
    at: float
    value: Tensor
    mask: Tensor


def _clock(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("Supply a finite clock in sample periods")
    return float(value)


def _identity(model):
    # Detect ordinary in-place updates, moving the network, and replacing its
    # front end. Changing weights invalidates features from earlier events.
    try:
        return tuple(
            (id(p), p._version, p.device, p.dtype) for p in model.encoder.sensors.parameters()
        )
    except RuntimeError as exc:
        raise ValueError("Construct the model outside inference_mode before caching") from exc


class RollingContext:
    """Retain a bounded number of observations per sensor for live predictions.

    Use one instance per independent stream or synchronized batch. All event
    times are scalar multiples of the same sample period, in ascending order.
    A call to push accepts one timestamp and one measurement per supplied
    sensor. Use a presence mask for a missed reading. Omitting a sensor means
    no new reading was scheduled. Never reuse a window across episodes.

    Only the current and later origins are available. Use reset to start
    again or adopt updated encoder weights. Inference requires an eval-mode
    FP32 model with autocast disabled. This object is not thread safe.
    """

    def __init__(self, model: FiberJEPA, *, capacity: int | Mapping[str, int], max_age: float):
        self.model = model
        self.max_age = _clock(max_age)
        if self.max_age < 0 or self.max_age > torch.finfo(torch.float32).max:
            raise ValueError("Use a nonnegative age representable in FP32")
        if isinstance(capacity, int):
            limits = dict.fromkeys(STREAMS, capacity)
        elif isinstance(capacity, Mapping):
            limits = dict(capacity)
        else:
            raise ValueError("Specify an event count or sensor capacities")
        if (
            not limits
            or set(limits) - set(STREAMS)
            or any(type(x) is not int or x < 1 for x in limits.values())
        ):
            raise ValueError("Specify positive capacities for known sensors")
        self._queues = {k: deque(maxlen=v) for k, v in limits.items()}
        self.reset()

    def reset(self):
        """Discard all observations and bind to the current model and device."""
        for q in self._queues.values():
            q.clear()
        self._time = None
        self._batch = None
        self._device = self.model.encoder.prior.device
        self._params = _identity(self.model)
        if any(p.is_floating_point() and p.dtype != torch.float32 for p in self.model.parameters()):
            raise ValueError("Use FP32 model parameters")
        self._check()

    @property
    def counts(self):
        return {k: len(q) for k, q in self._queues.items()}

    @property
    def tensor_bytes(self):
        """Live event tensor payload. Excludes model, object overhead and transient work."""
        return sum(
            t.numel() * t.element_size()
            for q in self._queues.values()
            for row in q
            for t in (row.value, row.mask)
        )

    def _check(self):
        if self.model.training or torch.is_autocast_enabled(self._device.type):
            raise ValueError("Use eval mode and disable autocast")
        if self._params != _identity(self.model):
            raise ValueError("The input encoder changed. Reset the context")

    def _advance(self, at):
        for q in self._queues.values():
            while q and at - q[0].at > self.max_age:
                q.popleft()
        self._time = at

    def _time_of(self, value):
        self._check()
        at = _clock(value)
        if self._time is not None and at < self._time:
            raise ValueError("Out-of-order event or prediction")
        return at

    @torch.inference_mode()
    def push(self, at: float, inputs: Context):
        """Add an event atomically. All values must have a singleton time axis."""
        at = self._time_of(at)
        if not inputs or set(inputs) - self._queues.keys():
            raise ValueError("Supply one or more configured sensors")
        batch = self._batch
        staged = {}
        for name, signal in inputs.items():
            q = self._queues[name]
            if q and at == q[-1].at:
                raise ValueError("Duplicate time for one sensor")
            x = signal.values
            if x.ndim < 3 or x.shape[1] != 1 or signal.times is not None:
                raise ValueError("Use one measurement and supply time only to push")
            if batch is None:
                batch = len(x)
            if len(x) != batch or x.device != self._device:
                raise ValueError("All events must share batch size and model device")
            samples = parse(name, signal)
            if name in NUMERIC:
                value, mask = samples.values, samples.channels
            else:
                value, mask = self.model.encoder.sensors.content(name, samples)
            # No event retains an input view, a large caller buffer or a gradient graph.
            staged[name] = _Event(at, value.clone(), mask.clone())
        self._advance(at)
        self._batch = batch
        for name, item in staged.items():
            self._queues[name].append(item)
        return self

    @torch.inference_mode()
    def observe(self, at: float) -> Memory:
        """Move the prediction origin and re-embed the retained history at its current ages."""
        at = self._time_of(at)
        self._advance(at)
        numeric = {}
        media = {}
        for name, q in self._queues.items():
            if not q:
                continue
            dt = torch.tensor(
                [item.at - at for item in q], device=self._device, dtype=torch.float32
            )
            v = torch.cat([item.value for item in q], 1)
            mask = torch.cat([item.mask for item in q], 1)
            if name in NUMERIC:
                numeric[name] = Signal(v, times=dt, channels=mask)
            else:
                times = dt[None].expand(len(v), -1).masked_fill(~mask.any(-1), 0)
                media[name] = (v, mask, times)
        if not numeric and not media:
            raise ValueError("No observations remain at this time")
        return self.model.encoder._assemble(numeric, media)

    @torch.inference_mode()
    def predict(self, at: float, requests, plan: Tensor | None = None, **kwargs):
        """Forward the same requests, prefix plan and optional cue as FiberJEPA.predict."""
        return self.model.predict(self.observe(at), requests, plan, **kwargs)
