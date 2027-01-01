"""One forward model and inverse across four domains. No task prompt.
Only the actuator interface removes unused command coordinates. Use the
official PFI serial evaluation protocol, with no additional observations.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import omni_v12_pfi_second as runner
from . import omni_v12_via as shared
from .omni_v12_cache import file_digest
from .omni_v12_cycle import read
from .omni_v12_pfi_split import OUT


def get_model(fit, mode, steps):
    folder = shared.ROOT / f"{mode}_{fit}"
    cfg = read(folder / "plan.json")
    assert cfg["source"] == file_digest(Path(shared.__file__))
    assert (
        cfg["fit"] == fit
        and cfg["mode"] == mode
        and cfg["tasks"] == shared.TASKS
        and cfg["cfg"] == shared.CFG
    )
    assert all(file_digest(OUT / task / "panels.json") == cfg["panels"][task] for task in shared.TASKS)
    f = folder / f"ema_{steps}.pt"
    cert = read(f.with_suffix(".json"))
    assert cert["sha"] == file_digest(f) and cert["steps"] == steps
    p = torch.load(f, map_location="cpu", weights_only=True)
    assert p["step"] == steps and p["plan"] == cert["plan"] == file_digest(folder / "plan.json")
    net = shared.build(mode)
    net.load_state_dict(p["state"])
    return net.eval().to(memory_format=torch.channels_last), cert


def image(x):
    assert x.shape == (224, 224, 3) and x.dtype == np.uint8
    return torch.from_numpy(cv2.resize(x, (112, 112), interpolation=cv2.INTER_AREA))[None]


def score(z, goal, way):
    d = (z - goal[:, None]).square().mean(-1)
    path = (z - way).square().mean(-1)
    return d.amin(1) + 0.3 * d[:, -1], path.mean(1)


def select_action(z, goal, way):
    # A proposed bridge must improve the model's own goal and path costs.
    direct, path = score(z, goal, way)
    return int((direct[1] < 0.98 * direct[0]) & (path[1] < path[0]))


class Universal:
    def __init__(self, net, dim, kind):
        self.net = net
        self.dim = dim
        self.kind = kind

    @torch.inference_mode()
    def reset(self, g):
        self.prev = torch.zeros((1, 5, 5))
        self.goal = self.net.encoder(image(g))
        self.age = 0

    def unroll(self, z, way):
        history = self.prev
        seq = []
        latent = []
        for target in way.unbind(1):
            u = self.net.commands(z, target, history).clone()
            u[:, :, self.dim :] = 0.0
            z = self.net.next_state(z, u, history)
            history = u
            seq.append(u)
            latent.append(z)
        return torch.cat(seq, dim=1), torch.stack(latent, 1)

    @torch.inference_mode()
    def decide(self, x):
        z = self.net.encoder(image(x))
        assess = self.kind == "guard"
        if assess:
            plan, forecast = self.unroll(z, self.goal[:, None].expand(-1, 5, -1))
        if not assess or self.age > 0:
            bridge = shared.via(self.net, z, self.goal, self.prev, flat=self.kind == "flat")
            if self.kind == "reverse":
                bridge = bridge.flip(1)
            way = torch.cat([bridge, self.goal[:, None]], 1)
            commands, prediction = self.unroll(z, way)
            if not assess or select_action(torch.cat([forecast, prediction]), self.goal, way):
                plan = commands
        self.prev = plan[:, -5:].clone()
        self.age += 1
        return plan[0, :, : self.dim].numpy()


def run(task, mode, fit, steps, kind, lo, hi, settings):
    root = shared.ROOT / "eval" / f"{mode}_{steps}_{kind}"
    lock = root / task / "panels.json"
    original = OUT / task / "panels.json"
    if not lock.exists():
        lock.parent.mkdir(exist_ok=True, parents=True)
        with lock.open("xb") as f:
            f.write(original.read_bytes())
    assert file_digest(lock) == file_digest(original)

    def select(t, m, s):
        assert (t, m, s) == (task, mode, fit)
        net, cert = get_model(s, m, steps)
        return Universal(net, 5 if t == "cube" else 2, kind), dict(
            training=cert, policy=file_digest(Path(__file__)), rollout=kind
        )

    with patch.object(runner, "select", select), patch.object(runner, "OUT", root):
        runner.run(task, fit, mode, settings, lo, hi)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=shared.TASKS, required=True)
    p.add_argument("--mode", choices=shared.MODES, required=True)
    p.add_argument("--fit", type=int, choices=shared.SEEDS, required=True)
    p.add_argument("--steps", type=int, choices=shared.SNAPSHOTS, required=True)
    p.add_argument("--kind", choices=["bridge", "reverse", "flat", "guard"], default="bridge")
    p.add_argument("--lo", type=int, default=1)
    p.add_argument("--hi", type=int, default=1)
    p.add_argument("--settings", nargs="+", default=["off", "cross"])
    run(**vars(p.parse_args()))
