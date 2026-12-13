"""Render a common image stream for latency measurements from development data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.contour.design import DEV
from experiments.replication.design import COUNT, Body, Camera, generate
from experiments.transfer.records import require, sha

from .development import BASE, DRAW, pilot

FILES = Path("data/tempo/latency")
CASES = (0, 12, 22)


def trial(index):
    return Path("results/tempo-dev") / pilot(DRAW, BASE) / f"trial{index:02d}.npz"


def output(index):
    return FILES / f"stream{index:02d}.npz"


def read(index, source=False):
    file = output(index)
    with np.load(file, allow_pickle=False) as f:
        rgb = f["rgb"]
        require(f["index"].item() == index, "Wrong pair")
        if source:
            require(f["pilot"].item() == sha(trial(index)), "Different development stream")
        seed = int(f["rng"].item())
    require(rgb.shape == (26, COUNT, 224, 224, 3) and rgb.dtype == np.uint8, "Expected RGB frames")
    return torch.from_numpy(rgb), seed


@torch.no_grad()
def run(verify=False):
    from experiments.transfer.run import replay
    from experiments.transfer.scene import Renderer, Simulator

    torch.set_num_threads(2)
    settings, tasks = generate(DRAW, dict(DEV)[DRAW])
    FILES.mkdir(exist_ok=True, parents=True)
    for index in CASES:
        info, rows = settings[index], tasks[index]
        body = Body(**info["body"])
        sim = Simulator(body, COUNT, "cuda")
        eye = Renderer(body, Camera(**info["camera"]), "cuda")
        with np.load(trial(index), allow_pickle=False) as f:
            data = {k: f[k] for k in ("pusher", "velocity", "pose", "actions")}
        replay(sim, rows, data)
        p, v, q = sim.scene(rows[:, 0])
        pg, _, qg = sim.scene(rows[:, 1])
        images = [eye.render(pg, qg).clone()]
        for action in torch.as_tensor(data["actions"], device=sim.tdev).unbind(1):
            images.append(eye.render(p, q).clone())
            p, v, q = sim.step(p, v, q, action.contiguous())
        rgb = torch.stack(images).cpu()
        path = output(index)
        if not verify:
            with path.open("xb") as f:
                np.savez_compressed(
                    f, rgb=rgb.numpy(), rng=info["rng"], index=index, pilot=sha(trial(index))
                )
        saved, seed = read(index, source=True)
        require(torch.equal(saved, rgb) and seed == info["rng"], "Repeated render differs")
        print(path, sha(path), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify-only", action="store_true")
    run(cli.parse_args().verify_only)
