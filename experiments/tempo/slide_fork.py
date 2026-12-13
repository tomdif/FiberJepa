"""Try alternative slides from the first commanded slide on completed trials.

These forks start from privileged states. Their endpoint is the space opened
along a wall. Only the original benchmark run has a goal and a planner.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.replication.design import Body
from experiments.transfer.records import require

from .corner_panel import PAIRS, TRACES, verify
from .corner_set import clearance
from .pry import source

OUT = Path("results/tempo-slide")
FORCE = (0.125, 0.25, 0.50, 0.75, 1.0)
SPEED = (
    0.0,
    0.025,
    0.045,
    0.065,
    0.085,
    0.105,
    0.125,
    0.145,
    0.165,
    0.20,
    0.25,
    0.32,
    0.50,
    0.75,
    1.0,
)
MODES = ("constant", "pulse", "return", "double")
H = 16
LAYOUT = (len(MODES), len(FORCE), len(SPEED))
N = int(np.prod(LAYOUT))
BASE = int(np.ravel_multi_index((0, FORCE.index(1.0), SPEED.index(0.125)), LAYOUT))


def locate(d):
    mask = d["override"] & (np.sort(abs(d["actions"]), axis=-1) == [0.125, 1.0]).all(-1)
    row = np.where(mask.any(-1))[0]
    return row, mask.argmax(-1)[row]


def alternatives(u):
    """Normal and tangential magnitudes follow the signs of the recorded slide."""
    require(
        u.shape[-1] == 2 and u.ndim == 2 and (np.sort(abs(u), axis=-1) == [0.125, 1.0]).all(),
        "Not a slide",
    )
    step = np.arange(H)
    cycle = step % 6
    f = np.asarray(FORCE, dtype="f")[None, None, :, None, None, None]
    vel = np.asarray(SPEED, dtype="f")[None, None, None, :, None, None]
    orig = u[:, None, None, None, None]
    normal = np.broadcast_to(f, (1, len(MODES), len(FORCE), 1, H, 1)).copy()
    along = np.broadcast_to(vel, (1, len(MODES), 1, len(SPEED), H, 1)).copy()
    # Modulate tangential speed while retaining the press.
    along[:, 1, :, :, 1::2, :] *= 0.25
    # Every six moves make space, reposition and press from the new location.
    normal[:, 2, :, :, cycle == 4, :] = -0.45
    normal[:, 2, :, :, cycle == 5, :] = 0.40
    along[:, 2, :, :, cycle == 4, :] = -0.68
    along[:, 2, :, :, cycle == 5, :] = -0.32
    # The other return path keeps full pressure and reverses tangential travel.
    along[:, 3, :, :, cycle == 5, :] = -0.85
    return (
        (np.sign(orig) * np.where(abs(orig) == 1, normal, along))
        .reshape(len(u), N, H, 2)
        .astype("f")
    )


def simulate(body, cases, d):
    from experiments.transfer.scene import Simulator

    row, t = locate(d)
    count = len(row) * N
    sim = Simulator(body, count, "cuda")
    initial = sim.scene(cases[row, 0])
    states = []
    for k, a in zip(("pusher", "velocity", "pose"), initial, strict=True):
        observed = torch.as_tensor(d[k][row, t - 1], device="cuda")
        start = torch.where(torch.as_tensor(t[:, None] > 0, device="cuda"), observed, a)
        states.append(start.repeat_interleave(N, 0))
    p, v, q = states
    actions = torch.as_tensor(
        alternatives(d["actions"][row, t]).reshape(count, H, 2), device="cuda"
    )
    frames = []
    for a in actions.unbind(1):
        p, v, q = sim.step(p, v, q, a)
        frames.append(torch.cat((p, v, q), 1))
    z = torch.stack(frames, 1).view(len(row), N, H, 7).cpu().numpy()
    return dict(row=row, first=t + 1, states=z)


def audit(body, d, trace):
    row, t = locate(d)
    require(
        np.array_equal(trace["row"], row) and np.array_equal(trace["first"], t + 1), "Slide index"
    )
    z = trace["states"]
    require(
        z.shape == (len(row), N, H, 7) and z.dtype == np.float32 and np.isfinite(z).all(),
        "Slide response",
    )
    ref = np.concatenate([d[k] for k in ("pusher", "velocity", "pose")], -1)
    j = t[:, None] + np.arange(H)
    index = np.minimum(j, ref.shape[1] - 1)
    match = (j < ref.shape[1]) & (
        d["actions"][row[:, None], index] == d["actions"][row, t][:, None]
    ).all(-1)
    keep = np.logical_and.accumulate(match, 1)
    require(
        np.array_equal(z[:, BASE][keep], ref[row[:, None], index][keep]), "Slide continuation drift"
    )
    require(
        np.array_equal(z[:, 0], z[:, len(FORCE) * len(SPEED)]), "Same movement, different state"
    )
    return clearance(body, z[..., 4:]).max(-1), int(keep.sum())


def run(directory, base, verify_only):
    specs, tasks = verify()
    if not verify_only:
        directory.mkdir(exist_ok=True, parents=True)
    tic = time.monotonic()
    totals = np.zeros((N, 3), int)
    count = 0
    for j in range(PAIRS):
        body = Body(**specs[j]["body"])
        data = source(base, j)
        f = directory / f"trial{j:02d}.npz"
        test = simulate(body, tasks[j], data)
        if f.exists():
            with np.load(f, allow_pickle=False) as inp:
                saved = dict(inp)
            require(all(np.array_equal(v, saved[k]) for k, v in test.items()), "Slide replay")
        else:
            require(not verify_only, "Missing slide")
            saved = test
            with f.with_suffix(".part").open("xb") as fp:
                np.savez_compressed(fp, **saved)
            f.with_suffix(".part").rename(f)
        margin, prefix = audit(body, data, saved)
        row = (margin[..., None] >= np.array([18.0, 21.0, 30.0])).sum(0)
        totals += row
        count += len(margin)
        print(
            j,
            len(margin),
            row[BASE].tolist(),
            row.max(0).tolist(),
            prefix,
            round(time.monotonic() - tic, 1),
            flush=True,
        )
    print(
        "Inputs",
        count,
        "original",
        totals[BASE].tolist(),
        "best",
        totals.max(0).tolist(),
        totals.argmax(0).tolist(),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, default=OUT)
    cli.add_argument("--base", type=Path, default=TRACES)
    cli.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()))
