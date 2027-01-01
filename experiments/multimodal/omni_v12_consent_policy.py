"""Test the value of changing only the next four commands.

All candidate openings are compared with the original action. Score a
common braking continuation, a repeat of the original action and a repeat
of the last executed block. Require the proposed change to improve on
the original under every continuation and every transition fit.
"""

import torch

from . import omni_v12_joint_policy as joint

base = joint.base
motion = joint.motion
WIDTH = joint.WIDTH
LENGTH = joint.LENGTH
PREFIX = joint.PREFIX
KINDS = ["open", "consensus", "progress"]


def select(loss):
    assert loss.shape == (3, 4, 33)
    # Compare with choice zero separately for each fit and continuation.
    ratio = loss / loss[:, :, :1].clamp_min(1.0e-8)
    worst = ratio.amax((0, 1))
    best = int(worst.argmin())
    if worst[best] >= 1:
        return 0, worst
    return best, worst


def plateau(distance):
    assert distance.shape == (5,)
    return bool(distance[-2:].min() >= distance[:3].min())


def compare(head, z, v, g, mask, menu, last):
    n = len(menu)
    first = head(z.expand(n, -1, -1), v.expand(n, -1, -1), menu, mask.expand(n, -1))
    choices = torch.stack([torch.zeros_like(menu[0]), menu[0], last[0]])
    continuation = choices[:, None].expand(3, n, -1, -1).flatten(0, 1)
    next_ = head(first.repeat(3, 1, 1), (first - z).repeat(3, 1, 1), continuation, mask.expand(3 * n, -1))
    return torch.cat([first, next_]).float().sub(g.float()).square().mean((-2, -1)).reshape(4, n)


def action(net, head, kind, states, executed, goal, axes, remaining, noise):
    assert kind in KINDS and len(states) == len(executed) + 1 and 1 <= len(states) <= 5 and remaining > 0
    z = states[-1:]
    vel = z - states[-2:-1] if len(executed) else torch.zeros_like(z)
    last = executed[-1:] if len(executed) else z.new_zeros(1, 4, 8)
    mask = z.new_zeros(1, 8)
    mask[:, :axes] = 1.0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
        command, evt = base.predict(net, z, goal, vel, mask, last, remaining, "open")
        info = dict(
            use=False, screen=False, blocks=128, history=None, pick=evt["pick"], original=command.tolist()
        )
        if kind == "open" or len(executed) < 4:
            return command, info
        dist = states.float().sub(goal.float()).square().mean((-1, -2))
        info["distance"] = dist.tolist()
        if kind == "progress" and not plateau(dist):
            return command, info
        # Each model has independently to predict the previous observations
        # more accurately than v10. Count the three separate historical checks.
        history = [joint.recent(net, h, states, executed, mask) for h in head]
        info.update(history=history, blocks=152)
        if not all(h["changed"] for h in history):
            return command, info
        paths = motion.pool(noise, last[0].float().cpu().numpy(), axes)
        menu = torch.cat([command[None], torch.from_numpy(paths[:, 0]).to(device=z.device)])
        losses = torch.stack([compare(h, z.float(), vel.float(), goal, mask, menu, last) for h in head])
        ix, worst = select(losses)
        info.update(
            screen=True,
            noise=noise,
            choice=ix,
            use=bool(ix),
            blocks=548,
            losses=losses.tolist(),
            worst=worst.tolist(),
        )
        return menu[ix], info


class Planner(base.Planner):
    def __init__(self, net, ssl, kind, head, seed, budget=50):
        super().__init__(net, ssl, kind)
        self.head = head
        self.seed = seed
        self.budget = budget

    @torch.inference_mode()
    def plan(self, x, g, axes):
        z = self.encode(x)
        if self.steps == 0:
            self.g = self.encode(g)
            self.states = z
            self.actions = z.new_zeros(0, 4, 8)
        else:
            self.states = torch.cat([self.states, z])[-5:]
        cmd, evt = action(
            self.net,
            self.head,
            self.kind,
            self.states,
            self.actions,
            self.g,
            axes,
            self.budget - self.steps,
            self.seed + self.steps,
        )
        self.events.append(evt)
        self.actions = torch.cat([self.actions, cmd[None].float()])[-4:]
        self.steps += 4
        return cmd[None, :, :axes].contiguous().cpu().numpy()
