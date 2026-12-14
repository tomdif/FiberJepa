"""One observation encoder, one action-conditioned predictor, no task routing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import adaptive, paths, refinement, response, temporal
from .actions import COORDINATES, ActionCondition
from .layers import Block, Sensors, parameter
from .signals import (
    CHANNELS,
    STREAMS,
    Context,
    Forecast,
    Memory,
    parse,
)

Request = tuple[str, int]


@dataclass(frozen=True)
class Config:
    width: int = 96
    heads: int = 3
    depth: int = 2
    slots: int = 8
    latent: int = 96
    order: int = 7
    max_steps: int = 64
    decoder_depth: int = 2
    motion: bool = False
    stereo: bool = False
    response: bool = False
    aggregate: bool = False
    coordinates: str = "fiber"
    refinement: str = "none"
    temporal: bool = False
    paths: str = "none"

    def __post_init__(self):
        if (
            any(
                type(x) is not int or x <= 0
                for x in (
                    self.width,
                    self.heads,
                    self.depth,
                    self.slots,
                    self.latent,
                    self.max_steps,
                    self.decoder_depth,
                )
            )
            or self.width % self.heads
            or type(self.stereo) is not bool
            or type(self.motion) is not bool
            or type(self.temporal) is not bool
            or self.paths not in paths.MODES
            or type(self.response) is not bool
            or type(self.aggregate) is not bool
            or self.refinement not in (*refinement.MODES, "adaptive")
            or (self.refinement != "none" and not self.response)
            or self.coordinates not in COORDINATES
            or (self.coordinates != "fiber" and (self.aggregate or not self.motion))
            or type(self.order) is not int
            or self.order < 0
            or self.max_steps > 1024
            or self.order >= self.max_steps
        ):
            raise ValueError("Invalid model dimensions")


SIZES = {
    "micro": Config(),
    "small": Config(width=192, heads=6, depth=4, slots=12, latent=128),
    "base": Config(width=320, heads=8, depth=8, slots=16, latent=192, decoder_depth=3),
    "large": Config(width=512, heads=8, depth=12, slots=24, latent=256, decoder_depth=4),
}


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-6)


class Encoder(nn.Module):
    """Cross-attend once to all visible measurements, then mix a fixed number of slots."""

    def __init__(self, config: Config):
        super().__init__()
        d = config.width
        self.adaptive = config.refinement == "adaptive"
        self.keep_history = config.response and not self.adaptive
        self.keep_window = config.temporal or self.adaptive
        self.sensors = Sensors(d, motion=config.motion, stereo=config.stereo)
        self.prior = parameter(1, 1, d)
        self.slots = parameter(1, config.slots, d)
        self.read = Block(d, config.heads, 1.0)
        self.trunk = nn.ModuleList(
            Block(d, config.heads, 1 / math.sqrt(config.depth)) for _ in range(config.depth)
        )
        self.finish = nn.LayerNorm(d)
        self.key = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, config.latent, bias=False))
        # Paired fits share every original initialization, even after adding this residual.
        self.temporal = None
        if config.temporal:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() ^ 0x8475ACCB)
                self.temporal = temporal.Temporal(d, config.slots)
        self.paths = None
        if config.paths != "none":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() ^ 0x170911A3)
                self.paths = paths.ObservationPaths(d, config.slots, config.paths)

    def pack_trace(self, history, window, zero):
        if self.adaptive:
            return response.taps(window, zero, temporal.WINDOW)
        return response.taps(history, zero)

    def _tokens(self, name, media, history):
        if self.paths is not None and history is not None:
            self.paths.append(history, name, *media)
        return self.sensors.stamp(name, *media)

    def _inputs(self, name, data, history, previous=None):
        if self.paths is None:
            return self.sensors(name, data, previous)
        media = (*self.sensors.content(name, data, previous), data.times)
        return self._tokens(name, media, history)

    def forward(self, inputs: Context, *, check: bool = True) -> Memory:
        if not inputs or set(inputs) - set(STREAMS):
            raise ValueError("Supply one or more known sensor streams")
        return self._assemble(inputs, {}, check=check)

    def _assemble(self, inputs: Context, media: dict, *, check: bool = True) -> Memory:
        """One attention path for ordinary inputs and time-shifted cached media."""
        b = len(next(iter(inputs.values())).values if inputs else next(iter(media.values()))[0])
        device = self.prior.device
        tokens = [self.prior.expand(b, -1, -1)]
        masks = [torch.ones(b, 1, dtype=torch.bool, device=device)]
        zero = torch.zeros(b, CHANNELS, device=device)
        hidden = torch.zeros_like(zero, dtype=torch.bool)
        history = {} if self.keep_history else None
        history64 = {} if self.keep_window else None
        measured = {} if self.paths is not None else None
        anchors = []
        visible = []
        for name in STREAMS:
            anchor, seen = zero, hidden
            if name in media:
                source, mask = self._tokens(
                    name, media[name], measured if media[name][0].shape[1] > 1 else None
                )
                tokens.append(source)
                masks.append(mask)
            elif name in inputs:
                data = parse(name, inputs[name], check=check)
                if len(data.values) != b or data.values.device != device:
                    raise ValueError("Every observation must share the batch size and device")
                source, mask = self._inputs(
                    name, data, measured if data.values.shape[1] > 1 else None
                )
                response.append(history, name, data)
                temporal.append(history64, name, data)
                tokens.append(source)
                masks.append(mask)
                if name in ("state", "touch"):
                    # Persistence is a residual connection only for measured values at time zero.
                    seen = data.channels[:, -1] & (data.times[:, -1:] == 0)
                    anchor = data.values[:, -1].masked_fill(~seen, 0)
            anchors.append(anchor)
            visible.append(seen)
        slots = self.read(self.slots.expand(b, -1, -1), torch.cat(tokens, 1), torch.cat(masks, 1))
        if self.temporal is not None:
            slots = self.temporal(slots, history64)
        if self.paths is not None:
            slots = self.paths(slots, measured)
        for layer in self.trunk:
            slots = layer(slots)
        return Memory(
            self.finish(slots),
            torch.stack(anchors, 1),
            torch.stack(visible, 1),
            self.pack_trace(history, history64, zero),
        )

    def embed(self, memory: Memory) -> Tensor:
        return unit(self.key(memory.slots.mean(1)))


class FiberJEPA(nn.Module):
    """Predict any supported target from a heterogeneous observation set.

    Neither an environment index nor a task index is accepted. Cue vectors
    are embeddings in the same space as prediction targets. Querying time
    zero is always independent of future commands and cues.
    """

    def __init__(self, config: Config = Config()):
        super().__init__()
        self.config = config
        d = config.width
        self.encoder = Encoder(config)
        self.action = ActionCondition(
            d, config.order, config.max_steps, motion=config.motion, coordinates=config.coordinates
        )
        self.cue = nn.Linear(config.latent, d, bias=False)
        self.query = nn.Embedding(len(STREAMS), d)
        self.availability = nn.Linear(CHANNELS, d, bias=False)
        self.decode = nn.ModuleList(
            Block(d, config.heads, 1 / math.sqrt(config.decoder_depth))
            for _ in range(config.decoder_depth)
        )
        self.finish = nn.LayerNorm(d)
        self.project = nn.Sequential(
            nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, config.latent, bias=False)
        )
        self.numeric = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, CHANNELS))
        nn.init.normal_(self.numeric[-1].weight, std=0.002)
        nn.init.zeros_(self.numeric[-1].bias)
        self.response = response.Response(d, config.order) if config.response else None
        self.refiner = None
        if self.encoder.adaptive:
            self.refiner = adaptive.Adaptive(config.latent, config.order)
        elif config.refinement != "none":
            self.refiner = refinement.Refiner(config.latent, config.order, config.refinement)

    def observe(self, inputs: Context, *, check: bool = True) -> Memory:
        return self.encoder(inputs, check=check)

    def observe_stream(self, chunks) -> Memory:
        """Read an iterable of timestamped chunks at one fixed forecast origin.

        The online softmax stores a fixed-size accumulator regardless of the
        total number of tokens. This path is intended for inference.
        """
        from .streaming import read_chunks

        return read_chunks(self.encoder, chunks)

    def target(self, inputs: Context, *, check: bool = True) -> Tensor:
        """Encode target observations independently of the context and predictor."""
        return self.encoder.embed(self.observe(inputs, check=check))

    def predict(
        self,
        memory: Memory,
        requests: Sequence[Request],
        plan: Tensor | None = None,
        *,
        present: Tensor | None = None,
        channels: Tensor | None = None,
        cue: Tensor | None = None,
        aggregate_only: bool = False,
        check: bool = True,
    ) -> Forecast:
        """Predict jointly requested embeddings at nonnegative integer offsets.

        plan[B,H,A] contains issued controls 0 through H-1. A request at
        offset h sees only plan[:, :h]. If no plan is supplied, predict the
        passive future. present[B] marks rows with an available command plan.
        channels[B,A] specifies which actuators are physically present.
        """
        if not requests or any(
            name not in STREAMS or type(h) is not int or not 0 <= h <= self.config.max_steps
            for name, h in requests
        ):
            raise ValueError("Unknown target or out-of-range horizon")
        b = len(memory.slots)
        device = memory.slots.device
        kinds, steps = torch.tensor(
            [(STREAMS.index(k), h) for k, h in requests], dtype=torch.long, device=device
        ).unbind(-1)
        anchor = memory.anchors.index_select(1, kinds)
        visible = memory.visible.index_select(1, kinds)
        q = self.query(kinds) + self.encoder.sensors.clock(steps.float())
        q = q[None] + self.availability(visible.float())
        coeff = None
        if plan is not None:
            if self.action.raw and max(h for _, h in requests) > self.config.order + 1:
                raise ValueError("The chronological baseline requires a slot per command")
            if (
                plan.ndim != 3
                or len(plan) != b
                or max(h for _, h in requests) > plan.shape[1]
                or plan.device != device
            ):
                raise ValueError("Plan must cover every requested horizon and match the context")
            effect, coeff = self.action(
                plan,
                steps,
                present,
                channels,
                aggregate_only=self.config.aggregate or aggregate_only,
                check=check,
            )
            q = q + effect
        elif present is not None or channels is not None:
            raise ValueError("Provided a mask without a command plan")
        if cue is not None:
            if cue.shape != (b, self.config.latent) or (check and not torch.isfinite(cue).all()):
                raise ValueError("Invalid cue embedding")
            c = self.cue(cue * math.sqrt(self.config.latent))
            q = q + c[:, None] * (steps > 0)[None, :, None]
        for layer in self.decode:
            q = layer(q, memory.slots)
        q = self.finish(q)
        change = self.numeric(q).float()
        trace = memory.trace
        if self.encoder.adaptive:
            trace = trace[:, :, -response.TAPS :]
        if self.response is not None:
            change = change + self.response(q, trace, coeff)
        latent = unit(self.project(q))
        if self.refiner is not None:
            features = refinement.read(
                trace,
                kinds,
                steps,
                visible,
                coeff,
                latent,
                change,
                (self.config.order + 1) * CHANNELS,
                plan,
                present,
                channels,
                cue,
            )
            if self.encoder.adaptive:
                if any(name in ("state", "touch") and h > 0 for name, h in requests):
                    change = self.refiner(features, memory.trace, kinds, steps)
            else:
                change = self.refiner(features)
        return Forecast(latent, anchor + change)

    def forward(
        self, inputs: Context, requests: Sequence[Request], plan: Tensor | None = None, **kwargs
    ) -> Forecast:
        return self.predict(
            self.observe(inputs, check=kwargs.get("check", True)), requests, plan, **kwargs
        )

    def inverse(
        self,
        memory: Memory,
        goal: Memory,
        requests: Sequence[Request],
        *,
        slot_differences: bool = True,
        check: bool = True,
    ) -> Forecast:
        """Given a desired observation, estimate what could lead to it.

        The goal is independently encoded, can use other sensors, and never
        supplies physical anchors, channel masks or history to the decoder.
        Append the differences between corresponding slots to the context
        only for this inverse query. No new learned weights or task labels.
        This is separate from forecasting the effect of an issued plan.
        """
        if not requests or any(type(h) is not int or h <= 0 for _, h in requests):
            raise ValueError("Inverse queries require positive horizons")
        if (
            goal.slots.shape != memory.slots.shape
            or goal.slots.device != memory.slots.device
            or type(slot_differences) is not bool
        ):
            raise ValueError("Use paired scene and goal memories")
        cue = self.encoder.embed(goal)
        if slot_differences:
            difference = goal.slots - memory.slots
            memory = memory._replace(slots=torch.cat((memory.slots, difference), dim=1))
        return self.predict(memory, requests, cue=cue, check=check)

    def candidates(
        self,
        memory: Memory,
        requests: Sequence[Request],
        plans: Tensor,
        *,
        cue: Tensor | None = None,
        chunk_size: int = 64,
        aggregate_only: bool = False,
    ) -> Forecast:
        """Reuse one scene read across K plans. Returns [batch,K,queries,features]."""
        if (
            plans.ndim != 4
            or plans.shape[0] != len(memory.slots)
            or not plans.shape[1]
            or type(chunk_size) is not int
            or chunk_size < 1
        ):
            raise ValueError("Expected [batch,candidates,steps,channels] and positive chunk_size")
        latents = []
        values = []
        for group in plans.split(chunk_size, 1):
            b, n = group.shape[:2]
            repeated = Memory(*(v.repeat_interleave(n, dim=0) for v in memory))
            cond = cue.repeat_interleave(n, dim=0) if cue is not None else None
            pred = self.predict(
                repeated, requests, group.flatten(0, 1), cue=cond, aggregate_only=aggregate_only
            )
            latents.append(pred.latent.unflatten(0, (b, n)))
            values.append(pred.values.unflatten(0, (b, n)))
        return Forecast(torch.cat(latents, 1), torch.cat(values, 1))
