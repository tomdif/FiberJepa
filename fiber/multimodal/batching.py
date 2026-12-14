"""Run unrelated observation schemas through one encoder and predictor call.

A query is a single observation history. Collation never infers sensor
availability from a value, a task label, or another member of the batch.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import FiberJEPA, Request
from .signals import CHANNELS, NUMERIC, STREAMS, Context, Forecast, Samples, Signal, parse


@dataclass(frozen=True)
class Query:
    """One row with its own sensors and requested outputs.

    Signal values have a leading dimension of one. Supply an optional
    plan [1, steps, actuators], its channel mask [1, actuators] and an
    optional goal embedding [1, latent]. The caller provides values in
    trained units. Absence of a command program means passive forecasting.
    """

    history: Context
    requests: Sequence[Request]
    plan: Tensor | None = None
    channels: Tensor | None = None
    cue: Tensor | None = None


def _join(name: str, rows: Sequence[Query]) -> Signal:
    parsed: list[Samples | None] = [
        parse(name, row.history[name], check=False) if name in row.history else None for row in rows
    ]
    # Promote mono to the exact neutral second plane used in Sensors.forward.
    both = name == "audio" and any(p is not None and p.values.ndim == 5 for p in parsed)
    if both:
        for i, p in enumerate(parsed):
            if p is not None and p.values.ndim == 4:
                neutral = torch.full_like(p.values, 128)
                parsed[i] = p._replace(values=torch.stack((p.values, neutral), -1))
    steps = max(p.values.size(1) for p in parsed if p is not None)

    def stack(field):
        example = next(getattr(p, field) for p in parsed if p is not None)
        missing = example.new_zeros(1, steps, *example.shape[2:])

        def align(p):
            if p is None:
                return missing
            x = getattr(p, field)
            # Align the newest input to the right. Left padding stays absent in
            # the attention mask, derivative path, anchors and response taps.
            return torch.cat((missing[:, : steps - x.size(1)], x), 1)

        return torch.cat([align(p) for p in parsed], 0)

    return Signal(
        stack("values"),
        stack("valid"),
        stack("times"),
        stack("channels") if name in NUMERIC else None,
    )


def _check(row: Query, model: FiberJEPA):
    device = model.encoder.prior.device
    if not row.history or set(row.history) - set(STREAMS):
        raise ValueError("Each row needs a known sensor")
    for s in row.history.values():
        if (
            not isinstance(s, Signal)
            or s.values.ndim < 3
            or s.values.size(0) != 1
            or s.values.device != device
        ):
            raise ValueError("Each signal needs batch size one on the model device")
    if not row.requests or any(
        k not in STREAMS or type(h) is not int or not 0 <= h <= model.config.max_steps
        for k, h in row.requests
    ):
        raise ValueError("Invalid prediction request")
    p = row.plan
    if p is not None:
        if (
            p.device != device
            or p.ndim != 3
            or p.size(0) != 1
            or not p.is_floating_point()
            or not 1 <= p.size(1) <= model.config.max_steps
            or not 1 <= p.size(2) <= CHANNELS
            or max(h for _, h in row.requests) > p.size(1)
        ):
            raise ValueError("Each plan must cover its own requests on the model device")
    if row.channels is not None and (
        p is None
        or row.channels.shape != (1, p.size(2))
        or row.channels.dtype != torch.bool
        or row.channels.device != device
    ):
        raise ValueError("Invalid actuator mask")
    if row.cue is not None and (
        row.cue.shape != (1, model.config.latent)
        or not row.cue.is_floating_point()
        or row.cue.device != device
    ):
        raise ValueError("Invalid cue")


def _plans(rows: Sequence[Query], horizon: int):
    present = [row.plan for row in rows if row.plan is not None]
    if not present:
        return None, None
    device = present[0].device
    channels = max(p.size(2) for p in present)
    steps = max(horizon, max(p.size(1) for p in present))
    plans, masks = [], []
    for row in rows:
        p = row.plan
        if p is None:
            plans.append(torch.zeros(1, steps, channels, device=device))
            masks.append(torch.zeros(1, channels, dtype=torch.bool, device=device))
        else:
            mask = row.channels
            if mask is None:
                mask = torch.ones(1, p.size(2), dtype=torch.bool, device=device)
            extra = channels - p.size(2)
            plans.append(F.pad(p.float(), (0, extra, 0, steps - p.size(1))))
            masks.append(F.pad(mask, (0, extra)))
    return torch.cat(plans), torch.cat(masks)


def predict_batch(model: FiberJEPA, rows: Sequence[Query]) -> list[Forecast]:
    """One network invocation. Keep the original order of rows and requests.

    Missing times and sensors are padded and masked. The decoder can score
    the union of requests because queries do not attend to each other.
    Only each row's own results are returned, with the batch axis retained.
    Gradients are preserved. For very uneven lengths, bucket by shape to
    reduce padding. Use model.observe_stream for long individual histories.
    """
    if not rows:
        raise ValueError("Empty prediction batch")
    for row in rows:
        _check(row, model)
    inputs = {k: _join(k, rows) for k in STREAMS if any(k in row.history for row in rows)}
    union = list(dict.fromkeys((k, h) for row in rows for k, h in row.requests))
    index = {q: i for i, q in enumerate(union)}
    plan, channels = _plans(rows, max(h for _, h in union))
    cue = None
    if any(r.cue is not None for r in rows):
        # The bias-free cue projection maps a missing cue to exactly zero.
        missing = model.encoder.prior.new_zeros(1, model.config.latent)
        cue = torch.cat([r.cue.float() if r.cue is not None else missing for r in rows])
    result = model(inputs, union, plan, channels=channels, cue=cue)
    out = []
    for i, r in enumerate(rows):
        take = torch.tensor([index[k, h] for k, h in r.requests], device=result.latent.device)
        out.append(Forecast(*(value[i : i + 1].index_select(1, take) for value in result)))
    return out
