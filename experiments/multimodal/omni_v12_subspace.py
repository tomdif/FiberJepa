"""Infer a local controllable subspace using only imaginary impulses.
Plan a transient release of the directly controllable part of the goal
followed by convergence to the entire target. Apply one rule across domains.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import h5py
import torch

from . import omni_v12_integral_eval as base
from . import omni_v12_pfi_second as runner
from .omni_v12_cache import file_digest
from .omni_v12_pfi_split import BASE, FILES, OUT

MODES = ["stage", "permuted", "shoot"]


def projection(probes):
    # Smooth projection X^T(XX^T+lambda I)^(-1)X with damping relative
    # to observed movement scale, never to an environment identifier.
    gram = probes @ probes.T
    penalty = 0.06 * gram.diag().mean() + 1.0e-7
    coeff = torch.linalg.solve(gram + penalty * torch.eye(len(probes), device=gram.device), probes)

    def apply(dx):
        return (dx @ probes.T) @ coeff

    return apply


def controls(net, z, g, past, dim):
    seq = []
    for _ in range(5):
        u = net.commands(z, g, past).clone()
        u[:, :, dim:] = 0.0
        z = net.next_state(z, u, past)
        past = u
        seq.append(u)
    return torch.stack(seq, 1)


def basis(net, z, g, past, dim):
    # Fixed signed probes over every available direction at the current
    # observation and at the goal. Never send these probes to a simulator.
    amps = 0.45 * torch.eye(past.shape[-1], device=z.device)[:dim]
    plus = amps[:, None].expand(-1, past.shape[1], -1)
    v = torch.cat([plus, -plus], 0)
    x = torch.cat([z.expand(2 * dim, -1), g.expand(2 * dim, -1)])
    history = torch.cat([past.expand(2 * dim, -1, -1), torch.zeros_like(past).expand(2 * dim, -1, -1)])
    y = net.next_state(x, v.repeat(2, 1, 1), history)
    a, b, c, d = y.chunk(4)
    return v, torch.cat([a - b, c - d])


def search(net, z, g, past, dim, kind):
    direct = controls(net, z, g, past, dim)
    strokes, J = basis(net, z, g, past, dim)
    if kind == "permuted":
        J = J.roll(J.size(1) // 2, 1)
    project = projection(J)
    avoid = project(g - z)
    # Two durations and both sides of every local control direction.
    n = 1 + len(strokes)
    impulse = torch.cat([torch.zeros_like(strokes[:1]), strokes], 0).repeat(4, 1, 1)
    count = len(impulse)
    alpha = torch.tensor([0.0, 0.0, 0.95, 0.95], device=z.device).repeat_interleave(n)
    if kind == "shoot":
        alpha = alpha * 0.0
    duration = torch.tensor([1, 3, 1, 3], device=z.device).repeat_interleave(n)
    scale = direct[0, 0, :, :dim].square().mean().sqrt().clamp(0.09, 0.55)
    impulse = impulse * scale / 0.45 * 1.7
    x = z.expand(count, -1)
    v = past.expand(count, -1, -1)
    paths = []
    pred = []
    for j in range(5):
        stage = g - (alpha * (duration > j))[:, None] * avoid
        u = net.commands(x, stage, v)
        if j == 0:
            u = (u + impulse).clamp(-1, 1)
        if j == 1:
            u = (u - impulse * 0.65 * (duration == 1)[:, None, None]).clamp(-1, 1)
        u[:, :, dim:] = 0.0
        u[0] = direct[0, j]
        x = net.next_state(x, u, v)
        paths.append(u)
        pred.append(x)
        v = u
    bank = torch.stack(paths, 1)
    residual = torch.stack(pred, 1) - g[:, None]
    full = residual.square().mean(-1)
    indirect = (residual - project(residual)).square().mean(-1)
    if kind == "shoot":
        indirect = full
    ordinary = 0.55 * full.amin(1) + 0.35 * full[:, -1] + 0.10 * full.mean(1)
    # Reward early progress on what could not be changed directly.
    hard = indirect[:, :3].mean(1) * 0.5 + indirect[:, -1] * 0.5
    score = ordinary + 0.7 * hard
    select = (
        (score < score[0] * 0.98) & (ordinary <= ordinary[0] * 1.01) & (full[:, -1] <= full[0, -1] * 1.10)
    )
    win = score.masked_fill(~select, torch.inf).argmin()
    # argmin of an empty admissible set gives index zero, the original.
    assert torch.equal(bank[0], direct[0]) and bank.isfinite().all()
    return bank[win : win + 1]


class Staged(base.Universal):
    @torch.inference_mode()
    def reset(self, g):
        super().reset(g)
        self.first = True

    @torch.inference_mode()
    def decide(self, x):
        z = self.net.encoder(base.image(x))
        if self.first:
            u = controls(self.net, z, self.goal, self.prev, self.dim)
        else:
            u = search(self.net, z, self.goal, self.prev, self.dim, self.kind)
        self.prev = u[:, -1].clone()
        self.first = False
        return u.flatten(1, 2)[0, :, : self.dim].numpy()


def run(task, fit, kind, lo, hi):
    root = base.shared.ROOT / "eval" / f"integral_9600_{kind}"
    original = OUT / task / "panels.json"
    lock = root / task / "panels.json"
    if not lock.exists():
        lock.parent.mkdir(exist_ok=True, parents=True)
        with lock.open("xb") as dest:
            dest.write(original.read_bytes())
    assert file_digest(lock) == file_digest(original)
    with h5py.File(BASE / (FILES[task] + ".h5"), "r") as db:
        axes = db["action"].shape[-1]

    def select(t, m, s):
        assert (t, m, s) == (task, "integral", fit)
        net, cert = base.get_model(fit, "integral", 9600)
        return Staged(net, axes, kind), dict(
            training=cert,
            policy=file_digest(Path(__file__)),
            base=file_digest(Path(base.__file__)),
            rollout=kind,
        )

    with patch.object(runner, "select", select), patch.object(runner, "OUT", root):
        runner.run(task, fit, "integral", ["off", "cross"], lo, hi)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=base.shared.TASKS, required=True)
    p.add_argument("--fit", choices=base.shared.SEEDS, type=int, default=3072)
    p.add_argument("--kind", choices=MODES, required=True)
    p.add_argument("--lo", type=int, default=1)
    p.add_argument("--hi", type=int, default=1)
    run(**vars(p.parse_args()))
