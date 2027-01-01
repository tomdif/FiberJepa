"""Modify eight initial paths and preserve the full planner's search budget."""

from unittest.mock import patch

import torch

PREFIX = 0
VARIANTS = ["base", "tempo", "reverse"]


def substitute(samples, horizon, kind):
    assert samples.shape == (1, 80, 8, 4, 8) and 2 <= horizon <= 8 and kind in VARIANTS[1:]
    result = samples.clone()
    u = samples[0, 0, :horizon].float().clamp(-1, 1).flatten(0, 1)
    speed = u.new_tensor([0.5, 0.75, 1.5, 2.0])
    index = (speed[:, None] * torch.arange(len(u), device=u.device)).long().clamp(max=len(u) - 1)
    v = u[index]
    extra = torch.cat([v, 1.75 * v], 0).clamp(-1.0, 1.0)
    if kind == "reverse":
        extra = extra.flip(1)
    result[0, -8:, :horizon] = extra.view(8, horizon, 4, 8).to(samples.dtype)
    return result


class Search:
    def __init__(self, base, kind):
        assert kind in VARIANTS
        self.base = base
        self.kind = kind
        self.updates = []

    @torch.inference_mode()
    def run_episode(self, env, goal_rgb, axes, budget, seed):
        assert self.kind != "base"
        flow = self.base.omni5.flow
        original, sampler = flow.encode_context, flow.sample
        horizon = []

        def encode(*args, **kwargs):
            horizon.append(round(float(args[4].item()) * 8))
            return original(*args, **kwargs)

        def sample(*args, **kwargs):
            values = sampler(*args, **kwargs)
            assert len(horizon) == len(self.updates) + 1
            self.updates.append(len(env.actions))
            return substitute(values, horizon[-1], self.kind)

        with patch.object(flow, "encode_context", encode), patch.object(flow, "sample", sample):
            outcome = self.base.run_episode(env, goal_rgb, axes, budget, seed)
        assert self.updates == env.decisions
        return outcome
