"""Exact, bounded-context-storage version of the encoder's first attention layer."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from . import response, temporal
from .signals import CHANNELS, STREAMS, Memory, parse


class OnlineAttention:
    """Stable online softmax over successive key/value blocks.

    One prior token is always present. Masked blocks then contribute zero,
    even when a complete sensor is missing for one member of a batch.
    """

    def __init__(self, attention, x):
        self.attention = attention
        b, n, d = x.shape
        self.size = d // attention.heads
        q = attention.query(x).reshape(b, n, attention.heads, self.size).transpose(1, 2)
        self.q = F.rms_norm(q, (self.size,), eps=1e-5).float()
        self.total = torch.zeros_like(self.q)
        self.mass = torch.zeros_like(self.q[..., :1])
        self.peak = torch.full_like(self.mass, -torch.inf)

    def add(self, tokens, valid):
        b = len(tokens)
        kv = self.attention.key_value(tokens).reshape(b, -1, 2, self.attention.heads, self.size)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        k = F.rms_norm(k, (self.size,), eps=1e-5)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            logits = (self.q @ k.float().transpose(-1, -2)) / math.sqrt(self.size)
            logits.masked_fill_(~valid[:, None, None, :], -torch.inf)
            peak = torch.maximum(self.peak, logits.amax(-1, keepdim=True))
            correction = (self.peak - peak).exp()
            w = (logits - peak).exp()
            self.mass = self.mass * correction + w.sum(-1, keepdim=True)
            self.total = self.total * correction + w @ v.float()
            self.peak = peak

    def result(self):
        x = (self.total / self.mass).transpose(1, 2).flatten(2)
        return self.attention.out(x)


@torch.inference_mode()
def read_chunks(encoder, chunks):
    """Accumulate observations oldest first, using a common, fixed time origin.

    Supply absolute offsets relative to the forecast origin on every chunk,
    e.g. [-3,-2], then [-1,0]. Chunks may contain different sensor subsets.
    A changing time origin would change the embedding and needs a new read.
    """
    stream = None
    previous = {}
    history = {} if encoder.keep_history else None
    history64 = {} if encoder.keep_window else None
    measured = {} if encoder.paths is not None else None
    device = encoder.prior.device
    block = encoder.read
    for inputs in chunks:
        if not inputs or set(inputs) - set(STREAMS):
            raise ValueError("Invalid stream chunk")
        if stream is None:
            b = len(next(iter(inputs.values())).values)
            slots = encoder.slots.expand(b, -1, -1)
            stream = OnlineAttention(block.attention, block.before(slots))
            stream.add(
                encoder.prior.expand(b, -1, -1), torch.ones(b, 1, dtype=torch.bool, device=device)
            )
            anchors = torch.zeros(b, len(STREAMS), CHANNELS, device=device)
            visible = torch.zeros_like(anchors, dtype=torch.bool)
        for name, signal in inputs.items():
            if signal.times is None:
                raise ValueError("Chunked inference requires explicit observation times")
            if len(signal.values) != b or signal.values.device != device:
                raise ValueError("All chunks must have the same batch size and device")
            data = parse(name, signal)
            response.append(history, name, data)
            temporal.append(history64, name, data)
            stream.add(*encoder._inputs(name, data, measured, previous.get(name)))
            if name in ("state", "touch"):
                if encoder.sensors.rates is not None:
                    previous[name] = tuple(
                        x[:, -1:].clone() for x in (data.values, data.times, data.channels)
                    )
                i = STREAMS.index(name)
                seen = data.channels[:, -1] & (data.times[:, -1:] == 0)
                visible[:, i] = seen
                anchors[:, i] = data.values[:, -1].masked_fill(~seen, 0)
    if stream is None:
        raise ValueError("Empty observation history")
    slots = slots + block.scale * stream.result()
    slots = slots + block.scale * block.ff(slots)
    if encoder.temporal is not None:
        slots = encoder.temporal(slots, history64)
    if encoder.paths is not None:
        slots = encoder.paths(slots, measured)
    for layer in encoder.trunk:
        slots = layer(slots)
    return Memory(
        encoder.finish(slots), anchors, visible, encoder.pack_trace(history, history64, anchors)
    )
