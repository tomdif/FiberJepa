"""Verify exact deployment parity in the unscored engineering split."""

import numpy as np
import torch

from experiments.contour.design import DEV
from experiments.contour.run import episode
from experiments.replication.design import COUNT, generate
from experiments.replication.run import Inputs
from experiments.transfer.design import SEEDS, Body, Camera
from experiments.transfer.records import require
from experiments.transfer.run import replay, simulate
from experiments.transfer.scene import Renderer, Simulator
from fiber.tempo.controller import TempoPolicy

from .run import policy, smoke


@torch.no_grad()
def preflight():
    torch.set_num_threads(2)
    smoke()
    draw, n = DEV[0]
    settings, tables = generate(draw, n)
    for seed in SEEDS:
        stand_alone = TempoPolicy(COUNT, "cuda", seed=seed)
        tested = policy("tempo", seed, "cuda")
        for s, tasks in zip(settings[:2], tables[:2], strict=True):
            body = Body(**s["body"])
            eye = Renderer(body, Camera(**s["camera"]), "cuda")
            sim = Simulator(body, COUNT, "cuda")
            raw, _, trace = episode(tested, sim, eye, tasks, s["rng"])
            inputs, out = simulate(sim, eye, Inputs(stand_alone, "raw", s["rng"]), tasks)
            replay(sim, tasks, out)
            require(inputs == raw, "Deployment input mismatch")
            require(
                all(np.array_equal(v, trace[k]) for k, v in out.items()), "Different trajectory"
            )
            require(
                np.array_equal(trace["geometry"], stand_alone.geometry.cpu().numpy()),
                "Different fit",
            )
        print("Deployment agrees for seed", seed, flush=True)
        del stand_alone, tested
        torch.cuda.empty_cache()


if __name__ == "__main__":
    preflight()
