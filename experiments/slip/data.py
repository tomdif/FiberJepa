"""Read independent visual histories, keeping privileged labels separate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from experiments.tempo.tournament import BATCH, FILES, FOLDER, STEPS, TRAIN
from experiments.transfer.records import read, require, sha
from fiber.contour.controller import checkpoint_model
from fiber.pro.model import initial, next_state

from .collect import FRICTION, GROUPS, ROOT, verify
from .model import innovation, proposal

OUT = Path("models/slip")
TEACHER = Path("models") / FILES[0]
BLOCK = 4
HELD = tuple(i for i in GROUPS if i >= TRAIN)
LEARN = tuple(i for i in GROUPS if i < TRAIN)


def read_groups(indices, directory=ROOT, folder=FOLDER):
    practice = read(folder / "practice.json")
    if (directory / "index.json").exists():
        checks = {i["id"]: i["sha256"] for i in read(directory / "index.json")}
    else:
        checks = {}
    for start in range(0, len(indices), BLOCK):
        joined = []
        for j in indices[start : start + BLOCK]:
            f = f"set{j:04d}.npz"
            if checks:
                require(sha(directory / f) == checks[j], "Material trace digest")
            require(sha(folder / f) == practice[j]["digest"], "Original trace digest")
            with np.load(directory / f, allow_pickle=False) as arrays:
                data = dict(arrays)
            with np.load(folder / f, allow_pickle=False) as arrays:
                source = {k: arrays[k] for k in ("code", "action", "boxes")}
            verify(data, source)
            joined.append(
                (
                    data["after"],
                    data["impulse"],
                    source["code"][:, 0],
                    source["action"],
                    source["boxes"],
                )
            )
        yield tuple(np.stack(column) for column in zip(*joined, strict=True))


def sequence(after, impulse, first, action, boxes, device):
    """A row is one replay of an action sequence under one friction setting."""
    k = len(FRICTION)

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    def share(a):
        return tensor(a)[:, None].expand(-1, k, *a.shape[1:]).flatten(0, 2)

    after = tensor(after).flatten(0, 2)
    action = share(action)
    code = torch.cat((share(first)[:, None], after), 1)
    state = initial(code)
    state[:, 1:] = next_state(state[:, :-1], code[:, 1:], action)
    state[:, 2:, 8:10] = action[:, :-1]
    state = torch.cat((state, share(boxes)[:, None].expand(-1, STEPS + 1, -1)), -1)
    labels = tensor(impulse).flatten(0, 2)
    mu = tensor(FRICTION).repeat_interleave(BATCH).repeat(len(first))
    return state, action, labels, mu


def targets(raw):
    # Sum over simultaneous contacts and substeps, then compress large loads.
    normal, signed, absolute = raw[..., :3].unbind(-1)
    return torch.stack(
        [
            (normal / 500).asinh(),
            (signed / 120).asinh(),
            (absolute / 120).asinh(),
            3 * absolute / normal.clamp_min(1),
        ],
        -1,
    )


def teacher(device):
    return checkpoint_model(TEACHER, device)


@torch.no_grad()
def pack(base, state, action, impulses, mu):
    """Precompute the frozen visual forecast. The measured future is a target."""
    x, seen = state[:, :-1], state[:, 1:]
    f, frame, gate, y, z = proposal(base, x, action)
    discrepancy, weight = innovation(x, y, seen, frame)
    return dict(
        f=f,
        frame=frame,
        gate=gate,
        y=y[..., :6],
        z=z,
        actual=seen[..., :6],
        future=base.code(seen),
        discrepancy=discrepancy,
        weight=weight,
        impulse=targets(impulses),
        mu=mu[:, None, None],
        active=(seen[..., 12:14].norm(dim=-1, keepdim=True) + 20 * seen[..., 14:15].abs() > 0.6),
    )


@torch.no_grad()
def cache(base, device, indices, directory=ROOT, folder=FOLDER):
    """Store features on device once for the matched fits."""
    data = {}
    n = len(indices) * len(FRICTION) * BATCH
    i = 0
    for raw in read_groups(indices, directory, folder):
        batch = pack(base, *sequence(*raw, device))
        size = len(batch["f"])
        for key, value in batch.items():
            if key not in data:
                data[key] = value.new_empty((n, *value.shape[1:]))
            data[key][i : i + size] = value
        i += size
    require(n == i, "Partial input")
    return data
