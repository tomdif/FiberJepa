"""A shared bank of five-command pushes.

Generate curved trajectories in the image plane. The first five commands
must be committed together. The tail is a forecast only. All policies receive
the same eight finalists when evaluated on the same observation and stream.
"""

from __future__ import annotations

import torch

from fiber.orbit.model import unit
from fiber.orbit.planner import Search, distance, pick

WIDTH = 8
STRIDE = 5


def goal_errors(y, g, origin):
    pos, turn, tip = distance(y, g, origin)
    pose = torch.hypot(pos, 57.0 * turn)
    joint = torch.hypot(pos, tip)
    gap = torch.maximum(joint, turn * (180.0 / torch.pi))
    return pose, gap, turn, tip


def endpoint(y, g, origin):
    """Favor a short route to the next contact while the shape is displaced."""
    pose, gap, turn, tip = goal_errors(y, g, origin)
    hand = y[..., :2] - y[..., 2:4]
    forward = (hand * unit(g[..., 2:4] - y[..., 2:4])).sum(-1)
    reach = (hand.norm(dim=-1) - 56).relu() + 0.45 * (forward + 12).relu()
    far = (pose / 32).clamp(0, 1)
    edge = ((y[..., 2:4] - 255.5).abs().amax(-1) - 195).relu()
    staging = pose + 0.42 * far * reach + 1.05 * edge + 0.035 * tip
    recovery = 0.65 * pose + 0.38 * tip.clamp_max(165) - 29.0 + 0.4 * edge
    base = torch.where((pose < 18) & (turn < 0.31), torch.minimum(staging, recovery), staging)
    return torch.where(gap < 17.5, -70.0 + gap + 0.28 * pose, base)


def gather(v, k):
    idx = k.view(*k.shape, *(1,) * (v.ndim - 2)).expand(*k.shape, *v.shape[2:])
    return v.gather(1, idx)


def shortlist(score, y, width=WIDTH):
    """Discount near-duplicate endpoints, retaining rank one unchanged."""
    top, order = score.topk(48, largest=False)
    z = gather(y[:, :, STRIDE - 1], order)[..., :6]
    v = torch.cat([z[..., :2] * 0.48, z[..., 2:4], z[..., 4:6] * 54.0], -1)
    d = ((v[:, :, None] - v[:, None]).square().sum(-1) / 310.0).clamp_max(6.0)
    similar = 21.0 * torch.exp(-d)
    # A plan already returned cannot be selected again even if all are alike.
    used = torch.zeros_like(top)
    choices = []
    for _ in range(width):
        k = (top + used).argmin(-1, keepdim=True)
        choices.append(k)
        used = torch.maximum(used, gather(similar, k).squeeze(1)).scatter(1, k, 1.0e6)
    return order.gather(1, torch.cat(choices, 1))


class Bank(Search):
    """The proposal and motion model are frozen across all comparisons."""

    def evaluate(self, x, g, boxes, origin, plans):
        y = self.model.rollout(x[:, None].expand(-1, self.n, -1), plans, boxes[:, None])
        risk = self.penalty(y, boxes)
        mid = endpoint(y[:, :, 4], g[:, None], origin[:, None]) + risk[:, :, 4]
        end = endpoint(y[:, :, 9], g[:, None], origin[:, None]) + risk[:, :, 9]
        # The robot can stop at five or revise its plan at the new image.
        cost = torch.minimum(mid, end + 16.0) + 0.22 * mid + 0.05 * risk[:, :, :5].mean(-1)
        return cost, y

    def __call__(self, x, g, boxes, origin, tick, warm=None):
        plans = self.fresh(x, g, boxes, tick)
        if warm is not None:
            plans = torch.cat([plans[:, : -self.keep], warm], 1)
        score, _ = self.evaluate(x, g, boxes, origin, plans)
        elite = pick(plans, score.topk(self.keep, largest=False).indices)
        noise = torch.randn_like(plans)
        change = (noise * 0.73 + noise[:, :, :1] * 0.54) * self.rate[None, :, None, None]
        refine = (elite.repeat(1, self.n // self.keep, 1, 1) + change).clamp(-1.0, 1.0)
        score, y = self.evaluate(x, g, boxes, origin, refine)
        idx = shortlist(score, y)
        return gather(refine, idx), gather(y, idx), score.gather(1, idx)
