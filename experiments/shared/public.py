"""Run a single weight file on every public draw under a common schedule.

These starts are familiar. Do not use this command to select settings.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber.data import Archive
from fiber.evaluate import close_env, make_env
from fiber.shared import control, direct, planner

from .data import TASKS, check
from .feedback import BATCH, simulate
from .published import COHORTS
from .transcript import ROOT

OUTPUT = ROOT / "public"


def build(path, device, name):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    kind = ck["config"].get("architecture")
    if kind == "FiberOne":
        return control.make(path, device, name)
    if kind == "SharedFiber":
        return planner.make(path, device, name)
    check(ck["variant"] == "plain", "Unknown architecture")
    return direct.make(path, device, name)


def run(models, settings, device, dest, smoke):
    check(not smoke or dest != OUTPUT, "Use scratch")
    check(len(set(p.stem for p in models)) == len(models), "Repeated fit")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    np.random.seed(42)
    # All controllers are constructed before opening the first environment.
    agents = {(p.stem, s): build(p, device, s) for p in models for s in settings}
    for task in TASKS:
        envs = []
        try:
            with Archive(task) as db:
                for _ in range(2 if smoke else BATCH):
                    envs.append(make_env(task))
                for (stem, name), agent in agents.items():
                    for label, group in COHORTS.items():
                        for e in group:
                            path = dest / stem / name / task / f"{label}_{e}.json"
                            simulate(agent, db, envs, e, label, path, smoke)
        finally:
            for env in envs:
                close_env(env)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models", type=Path, nargs="+")
    cli.add_argument("--settings", nargs="+", required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--dest", type=Path, default=OUTPUT)
    cli.add_argument("--smoke", action="store_true")
    run(**vars(cli.parse_args()))
