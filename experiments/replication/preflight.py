"""Use different cameras, objects and starts to test the RGB transform and pairing."""

from __future__ import annotations

import numpy as np
import torch

from experiments.transfer.design import METHODS, Body, Camera
from experiments.transfer.planners import Controller
from experiments.transfer.records import require
from experiments.transfer.run import replay, simulate, verify_sources
from experiments.transfer.scene import Renderer, Simulator

from .design import COUNT, DEV, MODES, generate, validate
from .rectify import NOMINAL, SIZE, Board, project
from .run import Inputs, check_pair, score


@torch.no_grad()
def preflight(device):
    verify_sources()
    torch.set_num_threads(2)
    settings, tasks = generate(DEV, n=16)
    validate(settings, tasks, n=16)
    residuals = []
    valid = []
    for s, table in zip(settings, tasks, strict=True):
        camera = Camera(**s["camera"])
        body = Body(**s["body"])
        eye = Renderer(body, camera, device)
        sim = Simulator(body, COUNT, device)
        p, _, q = sim.scene(table[:, 1])
        rgb = eye.render(p, q)
        mapping = Board(rgb)
        rectified = mapping(rgb)
        require(rectified.dtype == torch.uint8 and rectified.shape == rgb.shape, "Output RGB")
        baseline = (NOMINAL + 1) * 256 - 0.5
        projected = (camera.project(baseline) + 0.5) * SIZE / 512 - 0.5
        fitted = np.stack([(project(h, NOMINAL) + 1) * SIZE / 2 - 0.5 for h in mapping.matrices])
        residuals.extend(np.linalg.norm(fitted - projected, axis=-1).ravel())
        valid.extend(mapping.ok.tolist())
    print(
        "Development fits",
        sum(valid),
        "of",
        len(valid),
        "corner errors in image pixels, median, 99th and maximum",
        np.quantile(residuals, [0.5, 0.99, 1]),
        flush=True,
    )
    require(np.median(residuals) < 1.0, "Board estimate failed on the development set")

    s, table = settings[0], tasks[0]
    body = Body(**s["body"])
    sim = Simulator(body, COUNT, device)
    eye = Renderer(body, Camera(**s["camera"]), device)
    shared, processed = {}, {}
    for method in METHODS:
        policy = Controller(COUNT, device, "models/pro_0.pt", method)
        for mode in MODES:
            worker = Inputs(policy, mode, s["rng"])
            identity, out = simulate(sim, eye, worker, table)
            meta = worker.collect(out)
            check_pair(0, mode, dict(raw=identity, processed=meta), shared, processed)
            replay(sim, table, out)
            score(table, body, out)
            print("Paired and replayed", mode, method, flush=True)
            del worker
        del policy
        torch.cuda.empty_cache()
    require(processed[0, "raw"]["goal"] != processed[0, "rectified"]["goal"], "No image change")


if __name__ == "__main__":
    preflight(torch.device("cuda"))
