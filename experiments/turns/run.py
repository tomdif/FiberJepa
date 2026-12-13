"""Run a new set of independent sources. The controller receives only images."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from experiments.orbit.evaluate import batch
from experiments.paarbench.frozen import BASE
from fiber.orbit.reposition import Rim

from .segments import N, sets, short

OUT = Path("results/turns")


def controller(tag, fit, device):
    if tag == "motion":
        from .patience import Motion

        return Motion(fit=fit, device=device)
    if tag == "rim":
        return Rim(fit=fit, device=device)
    if tag in ("split", "across"):
        from .geometry import Across, Split

        return (Split if tag == "split" else Across)(fit=fit, device=device)
    if tag in ("interior", "inertia", "centered"):
        from .geometry import Centered, Inertia, Interior

        model = {"interior": Interior, "inertia": Inertia, "centered": Centered}[tag]
        return model(fit=fit, device=device)
    if tag in ("duplicate", "shift", "turn"):
        from .geometry import Duplicate, ShiftOnly, TurnOnly

        model = {"duplicate": Duplicate, "shift": ShiftOnly, "turn": TurnOnly}[tag]
        return model(fit=fit, device=device)
    if tag in ("space", "quiet"):
        from .patience import Quiet, Space

        return (Quiet if tag == "quiet" else Space)(fit=fit, device=device)
    if tag in ("feedback", "light", "neutral"):
        from .feedback import Feedback, Light, Neutral

        model = {"feedback": Feedback, "light": Light, "neutral": Neutral}[tag]
        return model(fit=fit, device=device)
    raise ValueError(tag)


def run(kind, tag, fit, out=OUT, device="cuda", replay=False):
    directory = out / kind / tag
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(BASE.resolve()), str(Path.cwd())]),
        "SDL_VIDEODRIVER": "dummy",
        "PYGAME_HIDE_SUPPORT_PROMPT": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    command = [
        ".venv/bin/python",
        "-m",
        "experiments.turns.simulator",
        kind,
        "--fit",
        str(fit),
        "--out",
        str(directory.resolve()),
        "--tag",
        tag,
    ]
    if replay:
        subprocess.run([*command, "--replay"], cwd=BASE, env=env, check=True)
        return
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=BASE, env=env
    ) as sim:
        try:
            planner = controller(tag, fit, device)
            batch(sim, N, planner)
            if sim.wait() != 0:
                raise RuntimeError("Failed simulation")
        except BaseException:
            sim.terminate()
            raise
    if not all((directory / short(name, j, fit)).exists() for name, j in sets(kind)):
        raise ValueError("Missing records")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+")
    cli.add_argument("--fit", type=int, default=0)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--replay", action="store_true")
    args = vars(cli.parse_args())
    tags = args.pop("tags")
    for name in tags:
        run("practice", name, **args)
