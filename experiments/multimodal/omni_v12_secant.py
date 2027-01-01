"""Test an online, task-free correction of the frozen world model.
Use the last observed mismatch to adjust only future increments parallel
to the motion the model expected. The first 25 commands are unchanged.
Other conditions reverse the sign or treat the error as free drift.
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

MODES = ["secant", "opposite", "drift"]


def transport(increment, expected, actual, kind):
    # A regularized rank-one update maps the last forecast toward its
    # realized outcome. Translate no orthogonal direction without evidence.
    e2 = expected.square().sum(-1, keepdim=True)
    a2 = actual.square().sum(-1, keepdim=True)
    d2 = increment.square().sum(-1, keepdim=True)
    delta = actual - expected
    coef = (increment * expected).sum(-1, keepdim=True) / (e2 + 0.15 * a2 + 1.0e-6)
    if kind == "opposite":
        coef = -coef
    if kind == "drift":
        coef = torch.full_like(coef, 0.2)
    update = coef * delta
    limit = (d2 * 0.49 / (update.square().sum(-1, keepdim=True) + 1.0e-9)).clamp(max=1.0).sqrt()
    return increment + 0.9 * limit * update


class Calibrated(base.Universal):
    @torch.inference_mode()
    def reset(self, g):
        super().reset(g)
        self.old = None
        self.expected = None

    @torch.inference_mode()
    def decide(self, x):
        start = z = self.net.encoder(base.image(x))
        seq = []
        prediction = torch.zeros_like(z)
        for j in range(5):
            u = self.net.commands(z, self.goal, self.prev).clone()
            u[:, :, self.dim :] = 0.0
            step = self.net.next_state(z, u, self.prev)
            increment = step - z
            prediction += increment
            # Keep the raw prediction for the next calibration. The command
            # history is identical to what is actually issued.
            if self.old is None:
                z = step
            else:
                z = z + transport(increment, self.expected, start - self.old, self.kind)
            self.prev = u
            seq.append(u)
        self.old = start
        self.expected = prediction
        return torch.cat(seq, dim=1)[0, :, : self.dim].numpy()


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
        return Calibrated(net, axes, kind), dict(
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
