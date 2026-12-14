"""Backpropagate a large aligned batch without retaining every encoder graph.

The objective is symmetric paired prediction, direct alignment and, with
three or more inputs, predicting one withheld stream from all the others.
The global gallery must contain distinct aligned examples. Treat missing
positives and repeated labels separately. No optimizer or model state is saved.

The first pass caches representations, inspired by Gao et al. (2021).
Two passes over small similarity tiles compute the partition functions and
first derivatives on both sides. Only a local slice of activations is replayed.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Protocol

import torch
from torch import Tensor

from ..model import FiberJEPA
from ..signals import STREAMS, Context, Signal, parse


class Peers(Protocol):
    """Equal local batch sizes. Gathering concatenates on axis zero, in rank order."""

    rank: int
    world: int

    def gather(self, local: Tensor) -> Tensor: ...


def _schema(names, omit):
    # Reuse each encoded key as a target and an alignment endpoint.
    keys = {k: i for i, k in enumerate(names)}
    matches = []
    index = len(names)
    denominator = len(names) * (len(names) - 1)
    for source in names:
        for target in names:
            if source != target:
                matches.append((index, keys[target], 1 / denominator, source + "_to_" + target))
                index += 1
    for a, b in combinations(names, 2):
        matches.append((keys[a], keys[b], 0.5 / denominator, None))
    if omit is not None:
        matches.append((index, keys[omit], 0.25, "joint_to_" + omit))
    return matches


def _sample(s, rows):
    return Signal(
        s.values[rows],
        None if s.present is None else s.present[rows],
        s.times if s.times is None or s.times.ndim == 1 else s.times[rows],
        None if s.channels is None else s.channels[rows],
    )


def _vectors(model, signals, omit):
    keys = []
    forecasts = []
    for k, v in signals.items():
        memory = model.observe({k: v}, check=False)
        keys.append(model.encoder.embed(memory))
        requests = [(t, 0) for t in signals if t != k]
        forecasts.extend(model.predict(memory, requests, check=False).latent.unbind(1))
    if omit is not None:
        other = {k: v for k, v in signals.items() if k != omit}
        forecasts.append(model(other, [(omit, 0)], check=False).latent[:, 0])
    return torch.stack(keys + forecasts, dim=1).float()


def _slices(begin, end, width):
    for i in range(begin, end, width):
        yield slice(i, min(end, i + width))


def _partition(x, y, rows, tile, temperature):
    """For the owned rows compute log normalizers and first-index hit credit."""
    logz = x.new_empty(len(rows))
    correct = torch.empty_like(logz)
    for q in _slices(rows.start, rows.stop, tile):
        sub = slice(q.start - rows.start, q.stop - rows.start)
        high = x.new_full((q.stop - q.start,), -torch.inf)
        accum = high
        best = torch.zeros_like(high, dtype=torch.long)
        for g in _slices(0, len(y), tile):
            scores = (x[q] @ y[g].T) / temperature
            accum = torch.logaddexp(accum, scores.logsumexp(1))
            value, ix = scores.max(1)
            best = torch.where(value > high, ix + g.start, best)
            high = high.maximum(value)
        logz[sub] = accum
        correct[sub] = best == torch.arange(q.start, q.stop, device=x.device)
    return torch.stack([logz, correct], dim=-1)


def _spread(x, rows):
    var, mean = torch.var_mean(x, dim=0, correction=0)
    d = x.shape[1]
    std = (var + 1e-6).sqrt()
    gap = 0.65 - math.sqrt(d) * std
    factor = -(gap > 0).float() / (math.sqrt(d) * len(x) * std)
    return gap.relu().mean(), (x[rows.start : rows.stop] - mean) * factor


def _side(x, y, left, right, rows, tile, temperature):
    """Derivative for owned x, both as a query and as a target for every y."""
    n = len(x)
    grad = torch.empty_like(x[rows.start : rows.stop])
    for q in _slices(rows.start, rows.stop, tile):
        sub = slice(q.start - rows.start, q.stop - rows.start)
        # Subtract the matched target once for the average of the two losses.
        residue = -y[q]
        for g in _slices(0, n, tile):
            score = (x[q] @ y[g].T) / temperature
            row = (score - left[q, None]).exp()
            col = (score - right[None, g]).exp()
            residue.addmm_(row + col, y[g], alpha=0.5)
        grad[sub] = residue / (n * temperature) - y[q] * (0.25 / n)
    spread, ds = _spread(x, rows)
    return spread, grad.add_(ds, alpha=0.1)


def _gather(local, peers):
    if peers is None or peers.world == 1:
        return local
    full = peers.gather(local.contiguous())
    if (
        full.shape != (len(local) * peers.world, *local.shape[1:])
        or full.device != local.device
        or full.dtype != local.dtype
    ):
        raise ValueError("Gather changed precision, shape or device")
    return full


@torch.no_grad()
def _differentiate(values, matches, tile, temperature, peers):
    """Keep only local derivatives. Gallery endpoints still receive all gradients."""
    count = len(values)
    offset = 0 if peers is None else peers.rank * count
    rows = range(offset, offset + count)
    bank = _gather(values, peers)
    fields = bank.transpose(0, 1)
    normalizers = []
    for i, j, _, _ in matches:
        for a, b in ((i, j), (j, i)):
            normalizers.append(_partition(fields[a], fields[b], rows, tile, temperature))
    stats = _gather(torch.stack(normalizers, dim=1), peers)
    loss = values.new_zeros(())
    grad = torch.zeros_like(values)
    metrics = {}
    for k, (i, j, weight, label) in enumerate(matches):
        x, y = fields[i], fields[j]
        first, second = stats[:, 2 * k, 0], stats[:, 2 * k + 1, 0]
        sx, dx = _side(x, y, first, second, rows, tile, temperature)
        sy, dy = _side(y, x, second, first, rows, tile, temperature)
        grad[:, i].add_(dx, alpha=weight)
        grad[:, j].add_(dy, alpha=weight)
        dot = (x * y).sum(-1).mean()
        entropy = (first.mean() + second.mean()) * 0.5 - dot / temperature
        loss.add_(entropy + 0.25 * (1 - dot) + 0.1 * (sx + sy), alpha=weight)
        if label is not None:
            metrics[label] = stats[:, 2 * k, 1].mean()
    if not torch.isfinite(loss) or not torch.isfinite(grad).all():
        raise FloatingPointError("Nonfinite paired objective or representation gradient")
    return grad, dict(metrics, loss=loss)


def backward_paired(
    model: FiberJEPA,
    signals: Context,
    *,
    omit: str | None = None,
    microbatch: int = 32,
    tile: int = 512,
    temperature: float = 0.07,
    bf16: bool = False,
    peers: Peers | None = None,
    check: bool = True,
) -> dict[str, Tensor]:
    """Accumulate the gradient of one global paired objective on this model.

    Use two or more aligned modalities. With three or more, pass 'omit' to add a
    prediction from all but the named stream. Use the same ordered sensor keys,
    settings, model state and number of distinct rows per worker. Each rank must
    own disjoint examples. All processes must enter the same collectives.

    For multiple workers the caller must SUM the resulting parameter gradients
    before clipping and stepping. There is already a global mean in the loss.
    Pass the plain FiberJEPA, without an automatic gradient reducer. No optimizer
    step happens here. All returned metrics are detached. For mixed precision
    use bf16=True with FP32 weights. Call outside autocast and inference mode.
    Precompute stochastic augmentation once. Inputs must not require gradients.
    """
    if not torch.is_grad_enabled():
        raise ValueError("Backward requires gradient mode")
    if not isinstance(model, FiberJEPA) or len(signals) < 2 or not set(signals) <= set(STREAMS):
        raise ValueError("Expected a FiberJEPA and at least two known input streams")
    if omit is not None and (omit not in signals or len(signals) < 3):
        raise ValueError(
            "A mixed prediction needs at least two visible inputs and a distinct target"
        )
    if any(type(x) is not int or x < 1 for x in (tile, microbatch)) or type(bf16) is not bool:
        raise ValueError("Invalid batch, tile or precision")
    if not (
        isinstance(temperature, (float, int))
        and not isinstance(temperature, bool)
        and math.isfinite(temperature)
        and temperature > 0
    ):
        raise ValueError("Expected a positive finite temperature")
    device = model.encoder.prior.device
    if torch.is_autocast_enabled(device.type) or any(
        p.dtype != torch.float32 for p in model.parameters()
    ):
        raise ValueError("Call outside autocast with FP32 parameters")
    world = peers.world if peers is not None else 1
    count = len(next(iter(signals.values())).values)
    if count < 1 or world * count < 2 or (peers is not None and not 0 <= peers.rank < world):
        raise ValueError("At least two aligned examples and valid worker ranks are required")
    for k, s in signals.items():
        if (
            len(s.values) != count
            or s.values.device != device
            or s.values.requires_grad
            or (s.times is not None and s.times.requires_grad)
        ):
            raise ValueError(
                "Expected fixed observations on the model device with equal batch sizes"
            )
        if check and not parse(k, s).valid.any(1).all():
            raise ValueError("A paired target is missing")
    slices = list(_slices(0, count, microbatch))

    def compute(rows):
        part = {k: _sample(v, rows) for k, v in signals.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            return _vectors(model, part, omit)

    with torch.no_grad():
        values = torch.cat([compute(s) for s in slices])
        grads, metrics = _differentiate(
            values, _schema(tuple(signals), omit), tile, temperature, peers
        )
    replay_error = values.new_zeros(())
    for sl in slices:
        rep = compute(sl)
        if check:
            replay_error = torch.maximum(replay_error, (values[sl] - rep.detach()).abs().max())
        rep.backward(grads[sl])
        del rep
    if check and not replay_error <= 1e-5:
        raise RuntimeError("Encoder changed during replay. Discard gradients")
    return metrics
