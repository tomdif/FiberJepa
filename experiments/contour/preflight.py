"""Check pairing and the deployment interface on development episodes only."""

import argparse

import numpy as np
import torch

from experiments.replication.design import COUNT, generate
from experiments.replication.run import Inputs, verify
from experiments.transfer.design import Body, Camera
from experiments.transfer.records import require
from experiments.transfer.run import replay, simulate
from experiments.transfer.scene import Renderer, Simulator
from fiber.contour.controller import ContourPolicy

from .design import ARMS, DEV, weights
from .run import check, controller, episode


@torch.no_grad()
def preflight(arms):
    verify()
    torch.set_num_threads(2)
    settings, tables = generate(*DEV[0])
    shared = {}
    examples = {}
    for arm in arms:
        policy = controller(arm, 0, "cuda")
        for s, tasks in zip(settings[:2], tables[:2], strict=True):
            j = s["pair"]
            body = Body(**s["body"])
            sim = Simulator(body, COUNT, "cuda")
            eye = Renderer(body, Camera(**s["camera"]), "cuda")
            raw, processed, record = episode(policy, sim, eye, tasks, s["rng"])
            check(shared, j, dict(raw=raw, processed=processed), record)
            if arm == "contour":
                examples[j] = record
        del policy
        torch.cuda.empty_cache()
        print("Paired and replayed", arm, flush=True)
    if examples:
        deployed = ContourPolicy(COUNT, "cuda", weights("contour", 0))
        for j, record in examples.items():
            s, tasks = settings[j], tables[j]
            sim = Simulator(Body(**s["body"]), COUNT, "cuda")
            eye = Renderer(Body(**s["body"]), Camera(**s["camera"]), "cuda")
            # Inputs in raw mode sets the search RNG and passes both images unchanged.
            raw, out = simulate(sim, eye, Inputs(deployed, "raw", s["rng"]), tasks)
            replay(sim, tasks, out)
            require(raw == shared["inputs", j][0], "Different input stream")
            for field, values in out.items():
                require(np.array_equal(values, record[field]), f"Deployment differs for {field}")
        print("Deployment reproduced every command, measurement, cost and state", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    preflight(p.parse_args().arms)
