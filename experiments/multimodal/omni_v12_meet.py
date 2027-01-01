"""Check both ends of each proposed four-command transition against the goal.

The reverse world is called on the goal and the proposal, with zero
velocity at the goal. Only predicted or observed states are inputs.
There is no access to a future action outside the current proposal.
"""

import copy

import torch
from torch.nn import functional as F

from . import omni_v12_predecessor as reverse
from . import omni_v12_recourse as base

WIDTH = base.WIDTH
LENGTH = base.LENGTH
PREFIX = 28
KINDS = ["open", "meet", "shuffled"]


def install(parent, path, plan, seed):
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert state["plan"] == plan and state["seed"] == seed
    dynamics = copy.deepcopy(parent)
    dynamics.load_state_dict(state["state"], strict=True)
    return dynamics.eval().requires_grad_(False)


def both(z, g, pred, commands, mask, dynamics, mode):
    n, h, p, d = pred.shape
    previous = torch.cat([z[None].expand(n, -1, -1, -1), pred[:, :-1]], 1)
    assert commands.shape == (n, h, 4, 8) and mode in ("meet", "shuffled")
    actions = (commands.roll(n // 2, 0) if mode == "shuffled" else commands).flatten(0, 1)
    endpoint = g.expand(n * h, -1, -1)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
        left = reverse.step(
            dynamics, endpoint, torch.zeros_like(endpoint), actions, mask.expand(n * h, -1)
        ).reshape(n, h, p, d)
    forward = (pred - g).float().square().mean(-1)
    backward = (previous - left).float().square().mean(-1)
    return forward, backward


def score(dynamics, z, g, pred, uncertainty, commands, mask, mode):
    forward, backward = both(z, g, pred, commands, mask, dynamics, mode)
    w = (z - g).square().mean(-1)
    w = 0.2 + 0.8 * w / w.mean().clamp_min(1.0e-5)
    distance = ((0.65 * forward + 0.35 * backward) * w).mean(-1)
    jitter = commands.flatten(1, 2).diff(dim=1).square().mean((1, 2))
    return (
        distance.amin(1)
        + 0.25 * distance[:, -1]
        + 0.08 * distance.mean(1)
        + 0.25 * uncertainty
        + 0.008 * jitter
    )


def predict(net, z, g, vel, mask, last, remaining, dynamics, mode):
    kind = "open"
    n = WIDTH
    h = max(2, min(6, (remaining + 3) // 4))
    ctx = net.flow.encode_context(z, g, vel, mask, z.new_full((1,), h / 8), last)
    samples = net.flow.sample(ctx, mask, k=16, steps=8)[0].float()
    u, tails = base.pool(samples, last[0], mask[0], torch.randn(4, 2, 8, device=z.device) * 0.85)
    repeat = lambda x: x.expand(n, *x.shape[1:])
    masks = repeat(mask)
    a, b = net.world.step_twin(repeat(z), repeat(vel), u, masks)
    p = F.layer_norm((a + b) * 0.5, (z.shape[-1],))
    future = net.flow.encode_context(p, repeat(g), p - z, masks, z.new_full((n,), max(1, h - 1) / 8), u)
    corrections = net.flow.sample(future, masks, k=1, steps=8)[:, 0, : LENGTH - 1].float()
    r = base.continue_from(tails, corrections, kind)
    pred, ta, tb = net.world.rollout_twin(p, p - z, r, masks)
    sequence = torch.cat([p[:, None], pred], 1).float()
    cmds = torch.cat([u[:, None], r], 1)
    unc = (
        (a - b).float().square().mean((1, 2)) + (ta - tb).float().square().mean((1, 2, 3)) * (LENGTH - 1)
    ) / LENGTH
    if mode == "open":
        value = base.score(z, g, sequence, unc, cmds)
    else:
        with torch.amp.autocast("cuda", enabled=False):
            value = score(dynamics, z, g, sequence, unc, cmds, mask, mode)
    pick = int(value.argmin())
    return u[pick], dict(
        pick=int(pick),
        cost=value[[0, pick]].tolist(),
        correction=float((tails - corrections).square().mean()),
    )


class Planner(base.Planner):
    def __init__(self, net, ssl, kind, dynamics):
        super().__init__(net, ssl, kind)
        self.dynamics = dynamics

    @torch.inference_mode()
    def plan(self, x, g, axes):
        if self.steps < PREFIX or self.kind == "open":
            old = self.kind
            self.kind = "open"
            try:
                return super().plan(x, g, axes)
            finally:
                self.kind = old
        z = self.encode(x)
        mask = z.new_zeros(1, 8)
        mask[:, :axes] = 1.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            cmd, event = predict(
                self.net,
                z,
                self.g,
                z - self.previous,
                mask,
                self.last,
                50 - self.steps,
                self.dynamics,
                self.kind,
            )
        self.previous = z
        self.last = cmd[None].float()
        self.steps += 4
        self.events.append(event)
        return self.last[:, :, :axes].contiguous().cpu().numpy()
