"""Require evidence at the beginning of an episode before intervening.

The windowed comparison can switch because a predictor becomes inaccurate
only during a difficult part of a familiar trajectory. Test the hypothesis
that the visual dynamics must already be poorly matched on the first four
transitions. Retain the rolling check as well, after admission.
"""

import torch

from . import omni_v12_consent_policy as previous

base = previous.base
motion = previous.motion
joint = previous.joint
PREFIX = previous.PREFIX
WIDTH = previous.WIDTH
LENGTH = previous.LENGTH
KINDS = ["open", "consensus", "entry"]


def phase(kind, past):
    assert kind in KINDS
    if kind != "entry":
        return kind
    if len(past) <= 4 or past[4]["screen"]:
        return "consensus"
    return "open"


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
        mode = phase(self.kind, self.events)
        cmd, evt = previous.action(
            self.net,
            self.head,
            mode,
            self.states,
            self.actions,
            self.g,
            axes,
            self.budget - self.steps,
            self.seed + self.steps,
        )
        evt["mode"] = mode
        self.events.append(evt)
        self.actions = torch.cat([self.actions, cmd[None].float()])[-4:]
        self.steps += 4
        return cmd[None, :, :axes].contiguous().cpu().numpy()
