"""Fork the first pry from archived recovery traces, for diagnosis only.

The simulator state just before the command is privileged. These are short
experiments measuring opening, with no planner, camera loop or task score.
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

OUT = Path("results/tempo-pry")
PUSH = (0.075, 0.125, 0.25, 0.45, 0.65, 0.85, 1.0)
# Positive values move the fingertip away from the wall, opposing the
# lateral part of the original command. The old lateral value is -0.5.
SIDE = (-1.0, -0.50, -0.25, -0.125, -0.05, 0.0, 0.03, 0.06, 0.10, 0.15, 0.20, 0.30, 0.45, 0.7, 1.0)
H = 8
MODES = ("steady", "first", "first_two", "after_two", "alternate")
LAYOUT = (len(MODES), len(PUSH), len(SIDE))
N = int(np.prod(LAYOUT))
ORIGINAL = (0, PUSH.index(1.0), SIDE.index(-0.5))
BASE = int(np.ravel_multi_index(ORIGINAL, LAYOUT))


def pry_controls(d):
    return d["override"] & (np.sort(abs(d["actions"]), axis=-1) == [0.5, 1.0]).all(-1)


def locate(d):
    """Identify the recorded constant-force phase by its signed two-axis command."""
    a = pry_controls(d)
    idx = np.where(a.any(-1))[0]
    first = a.argmax(-1)[idx]
    require((first > 0).all(), "Missing approach state")
    return idx, first


def alternatives(u):
    """Generate the same choices under rotations and reflections of the board."""
    require(
        u.shape[-1] == 2 and u.ndim == 2 and (np.sort(abs(u), axis=-1) == [0.5, 1.0]).all(),
        "Not a pry",
    )
    t = np.arange(H)
    use = np.stack([np.ones(H, bool), t < 1, t < 2, t >= 2, t % 2 == 0])
    drive = np.array(PUSH, dtype=np.float32)[None, None, :, None, None, None]
    side = np.array(SIDE, dtype=np.float32)[None, None, None, :, None, None]
    orig = u[:, None, None, None, None]
    prop = np.where(abs(orig) == 1, drive, -side) * np.sign(orig)
    v = np.where(use[None, :, None, None, :, None], prop, orig)
    return v.reshape(len(u), N, H, 2).astype(np.float32)


def simulate(body, d):
    from experiments.transfer.scene import Simulator

    row, t = locate(d)
    count = len(row) * N
    sim = Simulator(body, count, "cuda")
    p, v, q = [
        torch.as_tensor(d[k][row, t - 1], device="cuda").repeat_interleave(N, 0)
        for k in ("pusher", "velocity", "pose")
    ]
    cmd = alternatives(d["actions"][row, t])
    actions = torch.as_tensor(cmd.reshape(count, H, 2), device="cuda")
    frames = []
    for a in actions.unbind(1):
        p, v, q = sim.step(p, v, q, a)
        frames.append(torch.cat((p, v, q), 1))
    states = torch.stack(frames, 1).view(len(row), N, H, 7).cpu().numpy()
    return dict(row=row, first=t + 1, states=states)


def audit(body, d, trace):
    row, t = locate(d)
    require(
        np.array_equal(trace["row"], row) and np.array_equal(trace["first"], t + 1), "Pry index"
    )
    z = trace["states"]
    require(
        z.shape == (len(row), N, H, 7) and z.dtype == np.float32 and np.isfinite(z).all(),
        "Response",
    )
    # At every matching command prefix the saved motion must be identical.
    ref = np.concatenate([d[k] for k in ("pusher", "velocity", "pose")], -1)
    j = t[:, None] + np.arange(H)
    where = np.minimum(j, ref.shape[1] - 1)
    match = (j < ref.shape[1]) & (
        d["actions"][row[:, None], where] == d["actions"][row, t][:, None]
    ).all(-1)
    keep = np.logical_and.accumulate(match, 1)
    require(np.array_equal(z[:, BASE][keep], ref[row[:, None], where][keep]), "Continuation drift")
    for k in range(1, len(MODES)):
        alt = np.ravel_multi_index((k, *ORIGINAL[1:]), LAYOUT)
        require(np.array_equal(z[:, BASE], z[:, alt]), "Identical controls disagree")
    return clearance(body, z[..., 4:]).max(-1), int(keep.sum())


def source(directory, j):
    with np.load(directory / "clear_s0" / f"trial{j:02d}.npz", allow_pickle=False) as fp:
        return dict(fp)


def run(directory, base, verify_only):
    specs, _ = verify()
    if not verify_only:
        directory.mkdir(exist_ok=True, parents=True)
    tic = time.monotonic()
    totals = np.zeros(N, int)
    count = 0
    for j in range(PAIRS):
        body = Body(**specs[j]["body"])
        data = source(base, j)
        f = directory / f"trial{j:02d}.npz"
        if f.exists():
            with np.load(f, allow_pickle=False) as inp:
                saved = dict(inp)
            test = simulate(body, data)
            require(
                all(np.array_equal(v, saved[k]) for k, v in test.items()),
                "Different hardware replay",
            )
        else:
            require(not verify_only, "Missing trajectories")
            saved = simulate(body, data)
            with f.with_suffix(".part").open("xb") as fp:
                np.savez_compressed(fp, **saved)
            f.with_suffix(".part").rename(f)
        gaps, prefix = audit(body, data, saved)
        n = (gaps >= 30).sum(0)
        totals += n
        count += len(gaps)
        print(
            j,
            len(gaps),
            n[BASE],
            n.max(),
            (gaps >= 30).any(-1).sum(),
            prefix,
            round(time.monotonic() - tic, 1),
            flush=True,
        )
    print(
        "Inputs",
        count,
        "original",
        totals[BASE],
        "best",
        totals.max(),
        np.unravel_index(totals.argmax(), LAYOUT),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, default=OUT)
    cli.add_argument("--base", type=Path, default=TRACES)
    cli.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()))
