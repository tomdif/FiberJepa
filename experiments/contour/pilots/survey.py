"""Diagnostic on development pairs. The policy cannot import grading data."""

import numpy as np
import torch

from experiments.replication.design import COUNT, generate
from experiments.replication.run import Board, Body, Camera, Renderer, Simulator
from fiber.contour.outline import read
from fiber.pro.optics import Moments

DEVELOPMENT = 572923


@torch.no_grad()
def survey():
    torch.set_num_threads(2)
    settings, tables = generate(DEVELOPMENT, 16)
    for s, tasks in zip(settings, tables, strict=True):
        body = Body(**s["body"])
        sim = Simulator(body, COUNT, "cuda")
        eye = Renderer(body, Camera(**s["camera"]), "cuda")
        p, _, pose = sim.scene(tasks[:, 1])
        rgb = eye.render(p, pose)
        target = Board(rgb)(rgb)
        result = read(target.cpu().numpy())
        truth = body.boxes.copy()
        truth[:, :2] -= body.com
        truth *= 224 / 512
        theta = tasks[:, 1, 4]
        t = np.arctan2(result[:, 1], result[:, 0])
        sensor = Moments("cuda", trim=42)(target).cpu().numpy()
        phase = np.arctan2(sensor[:, 5], sensor[:, 4])

        def deg(a):
            return np.abs(np.rad2deg((a + np.pi) % (2 * np.pi) - np.pi))

        diff = abs(result[:, 2:10] - truth.ravel()).max(1)
        print(
            s["pair"],
            list(s["body"].values()),
            "box angle moment fit",
            np.quantile(
                np.stack([diff, deg(t - theta), deg(phase - theta), result[:, 10]]),
                [0.5, 1],
                axis=1,
            )
            .round(2)
            .tolist(),
            flush=True,
        )


if __name__ == "__main__":
    survey()
