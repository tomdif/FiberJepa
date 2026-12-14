"""Train on heterogeneous observations and targets with one shared predictor.

A row can ask for a missing sensor at the present, a future observation, or
both. The predictor never receives a target signal. Positives are defined
within each (sensor, horizon) gallery, where repeated identities can occur.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from .. import batching
from ..batching import Query, predict_batch
from ..model import FiberJEPA
from ..signals import NUMERIC, STREAMS, Context, Signal, parse


@dataclass(frozen=True)
class Target:
    """One observation, with its clock rebased to the requested time.

    A signal has a leading batch dimension of one. For numeric targets
    the final sample supplies the physical label at time zero on this clock.
    Repeat a string or integer identity for multiple valid matches within
    the same sensor and time. None gives this occurrence its own identity.
    """

    sensor: str
    horizon: int
    signal: Signal
    identity: str | int | None = None


@dataclass(frozen=True)
class Example:
    """Use the same units, availability, plan and cue conventions as Query."""

    history: Context
    targets: Sequence[Target]
    plan: Tensor | None = None
    channels: Tensor | None = None
    cue: Tensor | None = None

    def query(self):
        return Query(
            self.history,
            [(t.sensor, t.horizon) for t in self.targets],
            self.plan,
            self.channels,
            self.cue,
        )


class Loss(NamedTuple):
    """The total objective, latent part and unweighted numeric part."""

    loss: Tensor
    latent: Tensor
    numeric: Tensor


class _Gallery(NamedTuple):
    index: Tensor
    group: Tensor
    target: Tensor | None
    valid: Tensor | None


class _Values(NamedTuple):
    prediction: Tensor
    target: Tensor
    physical: Tensor


def _options(model, temperature, numeric_weight):
    if not isinstance(model, FiberJEPA):
        raise ValueError("Expected a FiberJEPA")
    if (
        any(
            type(x) not in (int, float) or not math.isfinite(x)
            for x in (temperature, numeric_weight)
        )
        or temperature <= 0
        or numeric_weight < 0
    ):
        raise ValueError("Use a positive temperature and a nonnegative numeric weight")


def _groups(model, rows, *, replay):
    """Read only masks, labels and public request metadata for the loss."""
    if not rows:
        raise ValueError("Expected a nonempty training batch")
    device = model.encoder.prior.device
    groups = {}
    present = []
    i = 0
    for row in rows:
        if (
            not isinstance(row, Example)
            or not row.targets
            or any(not isinstance(t, Target) for t in row.targets)
        ):
            raise ValueError("Each example needs at least one target")
        q = row.query()
        batching._check(q, model)
        if len(set(q.requests)) != len(q.requests):
            raise ValueError("Use one instance of each requested target per example")
        if replay:
            sources = (*q.history.values(), *(t.signal for t in row.targets))
            values = [q.plan, q.cue]
            for s in sources:
                if not isinstance(s, Signal):
                    raise ValueError("Expected a Signal")
                values.extend((s.values, s.times))
            if any(v is not None and v.requires_grad for v in values):
                raise ValueError("Use detached data for gradient replay")
        visible = [parse(k, s, check=False).valid.any() for k, s in q.history.items()]
        present.append(torch.stack(visible).any())
        for t in row.targets:
            key = (t.sensor, t.horizon)
            if t.horizon == 0 and t.sensor in q.history:
                raise ValueError("Remove the target sensor from a present-time context")
            if t.sensor == "action" and row.plan is not None and t.horizon > 0:
                raise ValueError("A plan cannot supervise its own action prediction")
            if (
                not isinstance(t.signal, Signal)
                or t.signal.values.device != device
                or t.signal.values.ndim < 3
                or len(t.signal.values) != 1
            ):
                raise ValueError("A target must be one observation on the model device")
            if t.identity is not None and type(t.identity) not in (str, int):
                raise ValueError("Use string or integer positive identities")
            s = parse(t.sensor, t.signal, check=False)
            y = valid = None
            if t.sensor in NUMERIC:
                present.append(s.valid[0, -1] & (s.times[0, -1] == 0))
                y = s.values[0, -1]
                valid = s.channels[0, -1]
            else:
                present.append(s.valid.any())
            identity = (i,) if t.identity is None else t.identity
            groups.setdefault(key, []).append((i, identity, y, valid))
            i += 1
    if not torch.stack(present).all():
        raise ValueError("Require visible history and target, with a current numeric endpoint")
    galleries = []
    for (sensor, horizon), items in groups.items():
        index, ids, y, flags = zip(*items, strict=True)
        unique = {key: i for i, key in enumerate(dict.fromkeys(ids))}
        if len(unique) < 2:
            raise ValueError(f"Need two distinct identities for {sensor} at {horizon}")
        galleries.append(
            _Gallery(
                torch.tensor(index, device=device),
                torch.tensor([unique[k] for k in ids], device=device),
                torch.stack(y) if sensor in NUMERIC else None,
                torch.stack(flags) if sensor in NUMERIC else None,
            )
        )
    return galleries


def _encode(model, rows):
    """One context call and one isolated target call, regardless of sensor count."""
    outputs = predict_batch(model, [row.query() for row in rows])
    goals = [Query({t.sensor: t.signal}, [(t.sensor, 0)]) for row in rows for t in row.targets]
    observations = {
        k: batching._join(k, goals) for k in STREAMS if any(k in q.history for q in goals)
    }
    return _Values(
        torch.cat([v.latent[0] for v in outputs]).float(),
        model.target(observations).float(),
        torch.cat([v.values[0] for v in outputs]).float(),
    )


def _std(x):
    std = (x.var(dim=0, correction=0) + 1e-6).sqrt()
    return F.relu(0.65 - math.sqrt(x.size(-1)) * std).mean()


def _dense(x, y, group, temperature):
    scores = x @ y.T / temperature
    correct = scores.masked_fill(group[:, None] != group[None, :], -torch.inf)
    return 0.5 * sum((scores.logsumexp(axis) - correct.logsumexp(axis)).mean() for axis in (0, 1))


def _tiles(size, width):
    for start in range(0, size, width):
        yield slice(start, min(start + width, size))


class _Tiled(torch.autograd.Function):
    """First derivatives of the bidirectional probability of any correct match.

    Each score contributes to one row and one column. Pass one accumulates the
    two log partitions and their positive-only counterparts. Pass two computes
    the softmax difference without retaining a quadratic autograd graph.
    """

    @staticmethod
    def forward(ctx, x, y, group, temperature, tile):
        n = len(x)
        partition = x.new_full((4, n), -torch.inf)
        rows, cols, positive_rows, positive_cols = partition.unbind()
        for i in _tiles(n, tile):
            for j in _tiles(n, tile):
                s = x[i] @ y[j].T / temperature
                p = s.masked_fill(group[i, None] != group[None, j], -torch.inf)
                for out, part, src, axis in (
                    (rows, i, s, 1),
                    (cols, j, s, 0),
                    (positive_rows, i, p, 1),
                    (positive_cols, j, p, 0),
                ):
                    torch.logaddexp(out[part], src.logsumexp(axis), out=out[part])
        ctx.save_for_backward(x, y, group, partition)
        ctx.temperature = temperature
        ctx.tile = tile
        return 0.5 * ((rows - positive_rows).mean() + (cols - positive_cols).mean())

    @staticmethod
    @once_differentiable
    def backward(ctx, scale):
        x, y, group, partition = ctx.saved_tensors
        rows, cols, pr, pc = partition.unbind()
        dx, dy = torch.zeros_like(x), torch.zeros_like(y)
        for i in _tiles(len(x), ctx.tile):
            for j in _tiles(len(y), ctx.tile):
                s = x[i] @ y[j].T / ctx.temperature
                p = s.masked_fill(group[i, None] != group[None, j], -torch.inf)
                w = (s - rows[i, None]).exp() - (p - pr[i, None]).exp()
                w.add_((s - cols[None, j]).exp() - (p - pc[None, j]).exp())
                dx[i].addmm_(w, y[j])
                dy[j].addmm_(w.T, x[i])
        scalar = scale / (2 * len(x) * ctx.temperature)
        return dx * scalar, dy * scalar, None, None, None


def _objective(values, galleries, temperature, numeric_weight, tile):
    latent = []
    numeric = []
    for index, group, target, valid in galleries:
        x = values.prediction.index_select(0, index)
        y = values.target.index_select(0, index)
        entropy = (
            _dense(x, y, group, temperature)
            if tile is None
            else _Tiled.apply(x, y, group, temperature, tile)
        )
        latent.append(entropy + 0.25 * (1 - (x * y).sum(-1).mean()) + 0.1 * (_std(x) + _std(y)))
        if target is not None:
            p = values.physical.index_select(0, index)
            err = F.smooth_l1_loss(p, target, beta=0.1, reduction="none")
            numeric.append(((err * valid).sum(-1) / valid.sum(-1)).mean())
    z = torch.stack(latent).mean()
    v = torch.stack(numeric).mean() if numeric else z.new_zeros(())
    result = Loss(z + numeric_weight * v, z, v)
    if not torch.isfinite(torch.stack(result)).all():
        raise FloatingPointError("Nonfinite mixed objective")
    return result


def mixed_loss(
    model: FiberJEPA,
    rows: Sequence[Example],
    *,
    temperature: float = 0.07,
    numeric_weight: float = 1.0,
) -> Loss:
    """Differentiable objective with a dense gallery per sensor and delay.

    Use at least two distinct identities per requested (sensor, horizon).
    Each gallery gets equal weight. Both sides of every prediction receive
    gradients. For numeric targets use a separate mean over numeric galleries,
    averaging only observed endpoint coordinates per row. Call loss.backward()
    on the first field of the result. The caller owns the optimizer.
    """
    _options(model, temperature, numeric_weight)
    galleries = _groups(model, rows, replay=False)
    values = _encode(model, rows)
    with torch.autocast(device_type=values.prediction.device.type, enabled=False):
        return _objective(values, galleries, temperature, numeric_weight, None)


def backward_mixed(
    model: FiberJEPA,
    rows: Sequence[Example],
    *,
    microbatch: int = 32,
    tile: int = 512,
    temperature: float = 0.07,
    numeric_weight: float = 1.0,
    bf16: bool = False,
) -> Loss:
    """Accumulate the same objective while retaining one microbatch graph.

    Supply FP32 parameters and detached, pre-augmented observations. Use the
    deterministic FiberJEPA with no stochastic modules or stateful hooks.
    Forward and replay use identical slices and precision. Partitions and
    representation gradients use FP32. This function never clears existing
    gradients, clips them or changes weights. Returned scalars are detached.
    """
    _options(model, temperature, numeric_weight)
    device = model.encoder.prior.device
    if (
        not torch.is_grad_enabled()
        or torch.is_autocast_enabled(device.type)
        or any(p.dtype != torch.float32 for p in model.parameters())
    ):
        raise ValueError("Replay requires gradient mode and FP32 weights outside autocast")
    if any(type(v) is not int or v < 1 for v in (microbatch, tile)) or type(bf16) is not bool:
        raise ValueError("Invalid microbatch, tile or precision")
    galleries = _groups(model, rows, replay=True)

    def compute(part):
        with torch.autocast(device_type=device.type, enabled=bf16, dtype=torch.bfloat16):
            return _encode(model, rows[part])

    with torch.no_grad():
        pieces = [compute(part) for part in _tiles(len(rows), microbatch)]
        cached = _Values(*(torch.cat(xs) for xs in zip(*pieces, strict=True)))
        del pieces
    for item in cached:
        item.requires_grad_()
    loss = _objective(cached, galleries, temperature, numeric_weight, tile)
    grad = torch.autograd.grad(loss.loss, cached, allow_unused=True)
    if not all(torch.isfinite(d).all() for d in grad if d is not None):
        raise FloatingPointError("Nonfinite gallery derivative")
    start = 0
    for part in _tiles(len(rows), microbatch):
        values = compute(part)
        stop = start + len(values.prediction)
        items = [
            (v, d[start:stop])
            for v, d in zip(values, grad, strict=True)
            if d is not None and v.requires_grad
        ]
        if items:
            out, delta = zip(*items, strict=True)
            torch.autograd.backward(out, delta)
        start = stop
    return Loss(*(s.detach() for s in loss))
