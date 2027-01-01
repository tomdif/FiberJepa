"""Predict coasting from the unlabelled support stream and adapt the strike.

Choose a strategy by observed dissipation. For slow decay, predict where
object momentum will carry it at the deadline. Unload the tip as soon as
sufficient forward velocity is present. No access to simulator quantities.
"""

import numpy as np

from .omni_v12_float_contact import Memory as Drift
from .omni_v12_landing import coast_factor
from .omni_v12_pooled_contact import OUT, View
from .omni_v12_pooled_contact import Memory as Predict
from .omni_v12_pooled_contact import fit as prior
from .omni_v12_stage import unit


def fit(j):
    rot, proof = prior(j)
    rates = []
    for k in range(len(proof["inputs"])):
        with np.load(OUT / f"c{j}_{k}.npz") as f:
            x, g = f["images"], f["goal"]
        v = View(x[0], g)
        if not v.ok:
            continue
        z = [v.previous] + [v.sense(y) for y in x[1:]]
        if any(y is None for y in z):
            continue
        z = np.stack(z)
        q = np.diff(z[:, 2:4], axis=0)
        r = np.linalg.norm(z[:, :2] - z[:, 2:4], axis=1)
        for t in range(1, len(q)):
            l = q[t - 1] @ q[t - 1]
            if l > 1 and min(r[t : t + 2]) > v.rg * 1.5 + 5:
                rates.append(float(q[t] @ q[t - 1] / l))
    rho = float(np.clip(np.median(rates), 0, 0.98)) if len(rates) > 4 else 0.4
    return (rot, rho), dict(proof, damping=rho, observed=len(rates))


class Skim(Drift):
    def __init__(self, net, rule, rotation, rho):
        super().__init__(net, "feather", rotation)
        self.mode = rule
        self.rho = rho

    def start(self, x, g):
        super().start(x, g)
        if not self.view.ok:
            return
        self.peel = False
        self.cap = {"switch": 0.62, "peel": 0.62, "touch": 0.48, "stop": 0.64, "delay": 0.62}[self.mode]

    def search(self, z):
        if self.mode == "switch":
            return super().search(z)
        x = z.numpy()
        r = x[:2] - x[2:4]
        d = self.view.goal[2:4] - x[2:4]
        v = self.vel[2:4].numpy()
        left = 20 - self.i
        travel = coast_factor(left - 1, self.rho) * v
        if self.engaged and self.steps >= 1:
            # An opposite tip command prevents its residual velocity adding
            # an unplanned second impulse. Return to the plan if undershot.
            clearance = 1.0 if self.mode == "stop" else 0.76
            if self.mode == "delay":
                clearance = 0.90
            if (
                (self.steps == 1 and self.mode in ("delay", "touch"))
                or travel @ d >= clearance * (d @ d)
                or np.linalg.norm(d - travel) < 7.0
            ):
                self.peel = True
            if self.peel:
                self.steps += 1
                deficit = d - travel
                if np.linalg.norm(deficit) < 11 or left < 4 or d @ deficit < 0 or self.steps < 3:
                    return self.send(2.2 * unit(r) if np.linalg.norm(r) < self.radius + 1 else np.zeros(2))
                self.peel = False
        return super().search(z)


def Memory(net, rule, context):
    rot, rho = context
    if rho < 0.77:
        return Predict(net, "pooled", rot)
    return Skim(net, rule, rot, rho)
