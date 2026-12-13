"""Replay identical practice commands on five surfaces. No policy acts here."""

from __future__ import annotations

import argparse
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from experiments.tempo.tournament import BATCH, FOLDER, STEPS, TRAIN, scene
from experiments.transfer.records import read, require, sha, write

from .meter import CHANNELS, SOURCE, meter, observe

ROOT = Path("data/slip")
FRICTION = (0.025, 0.125, 0.3, 0.55, 1.05)
NORMAL = FRICTION.index(0.3)
GROUPS = (*range(256), *range(TRAIN, TRAIN + 64))


@torch.no_grad()
def gather(kernel, source, j):
    from experiments.transfer.scene import Renderer, Simulator
    from fiber.contour.board import Board
    from fiber.contour.outline import read as outline
    from fiber.contour.pose import PhaseSensor
    from fiber.pro.optics import Moments

    body, view, cases, _ = scene(j)
    sim = Simulator(body, BATCH, "cuda")
    eye = Renderer(body, view, "cuda")
    cases = cases.repeat(BATCH // len(cases), 0)
    pg, _, qg = sim.scene(cases[:, 1])
    goals = eye.render(pg, qg)
    board = Board(goals)
    goals = board(goals)
    calibration = torch.as_tensor(outline(goals.cpu().numpy()), device="cuda")
    sensor = PhaseSensor(Moments(torch.device("cuda"), trim=42), torch.device("cuda"))
    sensor.calibrate(goals, calibration)
    require(np.array_equal(calibration[:, 2:10].cpu().numpy(), source["boxes"]), "Shape drift")
    commands = torch.from_numpy(source["action"]).to("cuda").transpose(0, 1).contiguous()
    labels, steps, errors = [], [], []
    for mu in FRICTION:
        sim.mu = mu
        state = sim.scene(cases[:, 0])
        readings = []
        for u in commands:
            state, forces, diff = observe(kernel, sim, state, u)
            readings.append(sensor(board(eye.render(state[0], state[2]))))
            labels.append(forces)
            errors.append(diff)
        steps.append(torch.stack(readings, 1))
    trace = torch.stack(steps).cpu().numpy()
    impulses = torch.stack(labels).view(len(FRICTION), STEPS, BATCH, -1).transpose(1, 2)
    drift = torch.stack(errors).amax(0)
    return dict(after=trace, impulse=impulses.cpu().numpy(), drift=drift.cpu().numpy())


def verify(data, source):
    k = (len(FRICTION), BATCH, STEPS)
    for result, dims in [("after", (*k, 6)), ("impulse", (*k, 4)), ("drift", (3,))]:
        a = data[result]
        require(a.shape == dims and np.isfinite(a).all(), result)
    require(np.array_equal(data["after"][NORMAL], source["code"][:, 1:]), "Reference RGB mismatch")
    require(np.all(data["drift"] == 0), f"Instrumented state differs {data['drift']}")
    n, t, ab, wall = np.moveaxis(data["impulse"].astype(np.float64), -1, 0)
    mu = np.asarray(FRICTION)[:, None, None]
    require(np.all(n >= 0) and np.all(wall >= 0), "Negative normal")
    require(np.all(np.abs(t) <= ab + 1e-5 * (1 + ab)), "Inconsistent shear")
    require(np.all(ab <= mu * n + 1e-5 * (1 + n)), "Friction cone exceeded")
    require(np.all(ab[n == 0] == 0), "Orphan friction")


def practice(folder, destination, limit, verify_only):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    destination.mkdir(parents=True, exist_ok=True)
    practice = read(folder / "practice.json")
    record = dict(
        generator=sha(__file__),
        adapter=sha(Path(__file__).with_name("meter.py")),
        simulator=SOURCE,
        channels=list(CHANNELS),
        mu=list(FRICTION),
        practice=sha(folder / "practice.json"),
        ids=list(GROUPS),
        train_until=TRAIN,
    )
    manifest = destination / "settings.json"
    if not manifest.exists():
        require(not verify_only and not any(destination.iterdir()), "Expected empty folder")
        write(manifest, record)
    require(record == read(manifest), "Changed settings")
    index = []
    start = time.monotonic()
    with nullcontext() if verify_only else meter() as kernel:
        for i, j in enumerate(GROUPS[:limit]):
            entry = folder / f"set{j:04d}.npz"
            path = destination / entry.name
            require(sha(entry) == practice[j]["digest"], "Practice digest")
            with np.load(entry, allow_pickle=False) as pack:
                source = {name: pack[name] for name in ("action", "code", "boxes")}
            if not path.exists():
                require(not verify_only, "Missing group")
                data = gather(kernel, source, j)
                verify(data, source)
                tmp = path.with_suffix(".part")
                with tmp.open("xb") as f:
                    np.savez_compressed(f, **data)
                tmp.replace(path)
            with np.load(path, allow_pickle=False) as pack:
                verify(dict(pack), source)
            index.append(dict(id=j, sha256=sha(path)))
            if i < 3 or (i + 1) % 20 == 0:
                print(i + 1, j, round(time.monotonic() - start, 2), flush=True)
    if limit == len(GROUPS):
        target = destination / "index.json"
        if not target.exists():
            require(not verify_only, "Missing index")
            write(target, index)
        require(read(target) == index, "Replay changed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=FOLDER)
    cli.add_argument("--destination", type=Path, default=ROOT)
    cli.add_argument(
        "--limit", type=int, choices=range(1, len(GROUPS) + 1), default=len(GROUPS), metavar="N"
    )
    cli.add_argument("--verify-only", action="store_true")
    practice(**vars(cli.parse_args()))
