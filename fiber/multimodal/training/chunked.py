"""Differentiable attention over sensor blocks with activation recomputation.

Divide observations before the learned front ends. Keep a small running
attention state between blocks and recompute their internal activations in
backward. The original inputs must stay available until backward completes.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint

from .. import paths, response, temporal
from ..signals import CHANNELS, NUMERIC, STREAMS, Context, Memory, Samples, Signal, parse
from ..streaming import OnlineAttention


def _check(signal, batch):
    x = signal.values
    if x.ndim < 3 or min(x.shape) < 1 or x.size(0) != batch:
        raise ValueError("Every observation must be nonempty and share one batch size")
    for item, shapes in (
        (signal.present, (x.shape[:2],)),
        (signal.times, (x.shape[1:2], x.shape[:2])),
        (signal.channels, (x.shape,)),
    ):
        if item is not None and (item.device != x.device or item.shape not in shapes):
            raise ValueError("Invalid mask, timestamp or device within a stream")


def _slice(signal, start, end):
    times = signal.times
    if times is None:
        offset = 1 - signal.values.size(1)
        times = torch.arange(
            start + offset, end + offset, device=signal.values.device, dtype=torch.float32
        )
    else:
        times = times[..., start:end]
    return (
        signal.values[:, start:end],
        None if signal.present is None else signal.present[:, start:end],
        times,
        None if signal.channels is None else signal.channels[:, start:end],
    )


def _read(name, items, device, check):
    signal = Signal(*(v.to(device) if v is not None else None for v in items))
    return parse(name, signal, check=check)


def _accumulate(encoder, name, overlap, measure, check, slots, state, *items):
    """Pure with respect to input tensors. Replay receives the very same boundary."""
    block = encoder.read
    reader = OnlineAttention(block.attention, block.before(slots))
    reader.total, reader.mass, reader.peak = state
    data = _read(name, items, slots.device, check)
    previous = None
    if overlap:
        previous = tuple(v[:, :1] for v in (data.values, data.times, data.channels))
        data = Samples(*(v[:, 1:] for v in data))
    history = {} if measure else None
    tokens, valid = encoder._inputs(name, data, history, previous)
    reader.add(tokens, valid)
    return (reader.total, reader.mass, reader.peak), history[name] if measure else None


def observe_chunked(
    model, inputs: Context, block_size: int | Mapping[str, int] = 32, *, check: bool = True
) -> Memory:
    """Encode a history with gradients, by re-evaluating each block in backward.

    Like model.observe, but allow each source to reside on the CPU while the
    model is on an accelerator. Use an integer number of readings per block,
    or one positive integer for each observed sensor. Supply a common sample
    clock. An implicit clock ends each complete history at zero.

    Auxiliary storage grows with the number of blocks, batch and slot size.
    Inference with a generator and no gradient should use model.observe_stream.
    Do not modify the model or inputs between the forward and backward passes.
    """
    if not inputs or set(inputs) - set(STREAMS):
        raise ValueError("Supply one or more known streams")
    if isinstance(block_size, Mapping):
        if set(inputs) - set(block_size) or set(block_size) - set(STREAMS):
            raise ValueError("Specify a block size for each sensor")
        sizes = block_size
    else:
        sizes = dict.fromkeys(inputs, block_size)
    if any(type(s) is not int or s < 1 for s in sizes.values()):
        raise ValueError("Block sizes must be positive integers")
    first = next(iter(inputs.values())).values
    if first.ndim < 3:
        raise ValueError("Each observation must have a batch and a time dimension")
    b = len(first)
    for s in inputs.values():
        _check(s, b)
    encoder = model.encoder
    device = encoder.prior.device
    block = encoder.read
    slots = encoder.slots.expand(b, -1, -1)
    reader = OnlineAttention(block.attention, block.before(slots))
    reader.add(encoder.prior.expand(b, -1, -1), torch.ones(b, 1, device=device, dtype=torch.bool))
    state = (reader.total, reader.mass, reader.peak)
    zero = torch.zeros(b, CHANNELS, device=device)
    hidden = torch.zeros_like(zero, dtype=torch.bool)
    anchors, visible = [], []
    history = {} if encoder.keep_history else None
    history64 = {} if encoder.keep_window else None
    measured = {}
    for name in STREAMS:
        anchor, seen = zero, hidden
        if name in inputs:
            s = inputs[name]
            length = s.values.size(1)
            measure = encoder.paths is not None and length > 1
            rates = encoder.sensors.rates is not None and name in ("state", "touch")
            for start in range(0, length, sizes[name]):
                end = min(length, start + sizes[name])
                # Include a single additional raw reading for backward
                # differences. That reading never enters attention twice.
                overlap = rates and start > 0
                step = partial(_accumulate, encoder, name, overlap, measure, check)
                items = _slice(s, start - int(overlap), end)
                state, p = checkpoint(
                    step, slots, state, *items, use_reentrant=False, preserve_rng_state=False
                )
                if measure:
                    measured[name] = paths.join(measured[name], p) if name in measured else p
            if name in NUMERIC:
                limit = temporal.WINDOW if history64 is not None else response.TAPS
                tail = _read(name, _slice(s, max(0, length - limit), length), device, check)
                response.append(history, name, tail)
                temporal.append(history64, name, tail)
                if name in ("state", "touch"):
                    seen = tail.channels[:, -1] & (tail.times[:, -1:] == 0)
                    anchor = tail.values[:, -1].masked_fill(~seen, 0)
        anchors.append(anchor)
        visible.append(seen)
    reader.total, reader.mass, reader.peak = state
    slots = slots + block.scale * reader.result()
    slots = slots + block.scale * block.ff(slots)
    if encoder.temporal is not None:
        slots = encoder.temporal(slots, history64)
    if encoder.paths is not None:
        slots = encoder.paths(slots, measured)
    for layer in encoder.trunk:
        slots = layer(slots)
    return Memory(
        encoder.finish(slots),
        torch.stack(anchors, 1),
        torch.stack(visible, 1),
        encoder.pack_trace(history, history64, zero),
    )
