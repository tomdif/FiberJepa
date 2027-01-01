"""Give frozen v10 only the last action block before its first observation.

The two controller variants each use the same history treatment on every
environment. After step four, the history comes entirely from execution.
"""

import numpy as np
import torch

from . import omni_v12_recourse as base

KINDS = [x + "_" + y for x in ("direct", "open") for y in ("empty", "past", "opposite")]


def request(commands, mode):
    assert commands.ndim == 2 and commands.shape[0] == 5 and 0 < commands.shape[1] <= 8
    assert np.isfinite(commands).all() and mode in ("empty", "past", "opposite")
    value = np.zeros((1, 4, 8), np.float32)
    if mode != "empty":
        value[0, :, : commands.shape[1]] = commands[-4:] * (1 if mode == "past" else -1)
    return value


class Planner(base.Planner):
    def __init__(self, net, ssl, kind, history):
        assert kind in KINDS
        method, mode = kind.split("_")
        super().__init__(net, ssl, method)
        self.initial = request(history, mode)
        self.width = history.shape[1]

    @torch.inference_mode()
    def plan(self, x, g, axes):
        assert self.width == axes
        z = self.encode(x)
        if self.steps == 0:
            self.g = self.encode(g)
            self.previous = z
            self.last = z.new_tensor(self.initial)
        mask = z.new_zeros(1, 8)
        mask[:, :axes] = 1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            if self.kind == "direct":
                h = max(2, min(6, (53 - self.steps) // 4))
                flow = self.net.flow
                context = flow.encode_context(
                    z, self.g, z - self.previous, mask, z.new_full((1,), h / 8), self.last
                )
                cmd = flow.sample(context, mask, k=2, steps=8)[:, 0, 0].float()
                evt = {}
            else:
                u, evt = base.predict(
                    self.net, z, self.g, z - self.previous, mask, self.last, 50 - self.steps, self.kind
                )
                cmd = u[None].float()
        self.events.append(dict(t=self.steps, previous=self.last[0, :, :axes].tolist(), **evt))
        self.steps += 4
        self.previous = z
        self.last = cmd
        return cmd[:, :, :axes].contiguous().cpu().numpy()
