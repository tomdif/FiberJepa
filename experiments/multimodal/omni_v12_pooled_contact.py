"""Make propagation through free space exact in the learned image chart.
Pool calibrated support motion to avoid driving a nearby object during
the first two probes. No access to geometry, scores, states or simulator.
"""

from pathlib import Path

import numpy as np
import torch

from .omni_v12_cache import file_digest
from .omni_v12_contact_adapt import OUT, ROOT
from .omni_v12_cycle import read
from .omni_v12_fixed import estimate_rotation
from .omni_v12_impulse import plane
from .omni_v12_inertia import read_map
from .omni_v12_inertia_views import View
from .omni_v12_landing import Landing


def fit(j):
    path = ROOT / f"c{j}"
    plan = read(path / "plan.json")
    samples = []
    hashes = []
    for k in range(len(plan["manifest"]["accepted_seeds"])):
        f = OUT / f"c{j}_{k}.npz"
        meta = read(path / f"probe_{k}.json")
        assert file_digest(f) == meta["sha"] and meta["plan"] == file_digest(path / "plan.json")
        hashes.append(meta["sha"])
        with np.load(f) as d:
            x, g, u = d["images"], d["goal"], d["actions"]
        view = View(x[0], g)
        if not view.ok:
            continue
        z = [view.previous] + [view.sense(im) for im in x[1:]]
        if any(v is None for v in z):
            continue
        p = np.diff(np.stack(z)[:, :2], axis=0)
        reg = 12.94 * u + 4.87 * np.vstack([np.zeros(2), u[:-1]])
        samples.append(np.c_[reg, p])
    rows = np.concatenate(samples)
    reg, y = rows[:, :2], rows[:, 2:]
    ix = np.linalg.norm(reg, axis=1) > 1.5
    for threshold in [5.0, 2.5, 1.5, 1.0]:
        rot = estimate_rotation(reg[ix], y[ix])
        ix = (np.linalg.norm(reg @ rot - y, axis=1) < threshold) & (np.linalg.norm(reg, axis=1) > 1.5)
    assert ix.sum() >= 8
    return rot, dict(
        rotation=rot.tolist(), n=int(ix.sum()), source=file_digest(Path(__file__)), inputs=hashes
    )


class Gate:
    def __init__(self, net):
        self.net = net
        self.rho = 0.947

    def __call__(self, z, v, w, last, u, rg, grid):
        y = self.net(z, v, w, last, u, rg, grid)
        rel = z[:, :2] - z[:, 2:4]
        own = self.net.free[0] * u + self.net.free[1] * last
        delta = own - v[:, 2:4]
        rot = plane(torch.stack([z[:, 4].cos(), z[:, 4].sin()], 1))
        field = read_map(grid, rel[:, None] + self.net.samples * delta[:, None], rot)
        gap = field[:, :, 0] * 8
        sweep = gap.amin(1)
        # An outgoing control can release a body that is touching at t=0.
        near = ((2.0 - sweep) / 2.0).clamp(0, 1)
        leaving = ((gap[:, 2] - gap[:, 0]) / 2.5).clamp(0, 1)
        k = near * (1 - leaving)
        free = torch.cat([own, v[:, 2:] * self.rho], 1)
        return free + k[:, None] * (y - free)


class Memory(Landing):
    def __init__(self, net, rule, rotation):
        self.gate = Gate(net)
        self.rule = rule
        self.frame = rotation
        super().__init__(self.gate if rule != "pooled" else net, "tap")

    def start(self, x, g):
        super().start(x, g)
        if self.rule != "online":
            self.rot = self.frame

    @torch.inference_mode()
    def act(self, x):
        if self.rule == "online":
            return super().act(x)
        if not self.view.ok:
            return np.zeros(2, dtype=np.float32)
        z = self.view.sense(x)
        if z is None:
            z = self.prev
        self.old = self.vel
        self.vel = torch.tensor(z - self.prev, dtype=torch.float32)
        self.prev = z
        self.gate.rho = self.inertia
        physical = self.search(torch.tensor(z, dtype=torch.float32))
        command = np.clip(physical.numpy() @ self.rot.T, -1, 1).astype(np.float32)
        self.last = torch.tensor(command @ self.rot, dtype=torch.float32)
        self.i += 1
        return command
