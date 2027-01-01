"""Use a learned four-view strike forecast to adjust a geometric approach.
Apply once at contact. Keep approach, control calibration and exit policy.
"""

import numpy as np
import torch

from .omni_v12_skim import Memory as old
from .omni_v12_skim import Skim
from .omni_v12_skim import fit as fit
from .omni_v12_tap_planner import Shooter


class Guided(Skim):
    def __init__(self, net, context, style):
        super().__init__(None, "delay", *context)
        self.surrogate = Shooter(net, "spin", context)
        self.style = style
        self.estimate = None

    def start(self, x, g):
        super().start(x, g)
        self.surrogate.start(x, g)
        self.change = None
        self.corrected = False

    def search(self, z):
        ref = super().search(z)
        if self.corrected or self.steps != 1 or not self.engaged:
            return ref
        self.corrected = True
        z = z.numpy()
        rel = z[:2] - z[2:4]
        _, other = self.surrogate.solve(z, rel[None], np.array([max(4, 19 - self.i)]), True)
        self.estimate = self.surrogate.estimate
        # Compensate for motion left from the final staging command.
        raw = other - 0.37 * self.last.numpy()
        raw = raw / max(abs(raw @ self.rot.T).max(), 1.0)
        predicted = ref.numpy()
        delta = raw - predicted
        if self.style == "direction":
            change = delta - predicted * ((delta @ predicted) / max(1.0e-7, predicted @ predicted))
            delta = 0.65 * change
        if self.style == "speed":
            delta = predicted * ((delta @ predicted) / max(1.0e-7, predicted @ predicted))
        if self.style == "guard" and (self.estimate[-1] > 14 or max(abs(self.vel[2:4].numpy())) > 0.56):
            return ref
        blend = {
            "blend": 0.50,
            "replace": 1.0,
            "guard": 0.5,
            "speed": 0.5,
            "direction": 0.50,
            "shuffle": 0.50,
        }[self.style]
        self.change = delta * blend
        return torch.tensor(predicted + self.change, dtype=torch.float32)


def Memory(net, rule, context):
    if context[1] < 0.77 or rule == "delay":
        return old(net, "delay", context)
    return Guided(net, context, rule)
