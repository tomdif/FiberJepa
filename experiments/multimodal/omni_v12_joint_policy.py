"""One adaptive controller for native image goals and short visual servoing.

The frozen flow search is the default. The learned predictor has to establish
a better local model on actions already taken. If it does, search a menu of
smooth paths, with or without a minimum predicted gain requirement. Fall
back to the entire default planner if either check fails.
"""

import torch

from . import omni_v12_margin_policy as margin
from . import omni_v12_recourse as base

motion = margin.earlier
KINDS = ["open", "nine", "margin"]
PREFIX = 16
WIDTH = 32
LENGTH = 4


def recent(net, head, states, executed, mask):
    old = states[:4].float()
    target = states[1:].float()

    def error(model):
        z = motion.forecast(net, model, old, torch.zeros_like(old), executed, mask.expand(4, -1))
        return (z.float() - target).square().mean((-1, -2))

    copy = (old - target).square().mean((-1, -2))
    a = error(None)
    b = error(head)
    return dict(
        changed=bool(motion.decide(a, b, copy)),
        reference=a.tolist(),
        alternative=b.tolist(),
        copy=copy.tolist(),
    )


def action(net, head, kind, states, executed, goal, axes, remaining, noise):
    assert kind in KINDS and len(states) == len(executed) + 1 and 1 <= len(states) <= 5 and remaining > 0
    z = states[-1:]
    vel = z - states[-2:-1] if len(executed) else torch.zeros_like(z)
    last = executed[-1:] if len(executed) else z.new_zeros(1, 4, 8)
    mask = z.new_zeros(1, 8)
    mask[:, :axes] = 1.0
    info = dict(use=False, screen=False, blocks=0, history=None)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
        if kind != "open" and len(executed) == 4:
            history = recent(net, head, states, executed, mask)
            info["history"] = history
            info["blocks"] += 8
            if history["changed"]:
                h = min(LENGTH, (remaining + 3) // 4)
                paths = motion.pool(noise, last[0].float().cpu().numpy(), axes)
                menu = torch.from_numpy(paths).to(device=z.device)
                cur = z.float().expand(WIDTH, -1, -1)
                v = vel.float().expand(WIDTH, -1, -1)
                for j in range(h):
                    new = head(cur, v, menu[:, j], mask.expand(WIDTH, -1))
                    cur, v = new, new - cur
                cost = (cur.float() - goal.float()).square().mean((-1, -2))
                info.update(
                    screen=True, proposed=cost.tolist(), noise=noise, blocks=info["blocks"] + WIDTH * h
                )
                info["use"] = kind == "nine" or margin.allow(dict(**history, cost=info["proposed"]))
                if info["use"]:
                    idx = int(cost.argmin())
                    return menu[idx, 0], dict(**info, pick=idx)
        command, evt = base.predict(net, z, goal, vel, mask, last, remaining, "open")
        info.update(pick=evt["pick"], blocks=info["blocks"] + WIDTH * LENGTH)
        return command, info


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
