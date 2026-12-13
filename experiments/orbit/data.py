"""Training-only states, velocities and commands from the optional multishape data."""

from __future__ import annotations

import hashlib
import io
import pickle
from pathlib import Path

import numpy as np
import torch

from experiments.transfer.records import require
from fiber.orbit.vision import CENTERED, COM, LABELS
from fiber.pro.model import rot

TRAIN = Path("research/PAARBench/data/pushobj_multishape/train")
DIGESTS = {
    "states.pth": "76e5b8f22c66d919a81b786a88889fb851dcf4ce80bb2ca8f2f3e349e741b768",
    "rel_actions.pth": "df2ef6bdc3d0c5b908224c7bea2a3e26619dd5068f9855668c10c9a9b0b1cfca",
    "velocities.pth": "e0339c384f8c46edb6a06d4d490e025d6214e4c8ceba1faeb590877477767158",
    "seq_lengths.pkl": "06ae0953afa5e74885382efb1563316bb1280bc26b0e0556580d092840e4b7fc",
    "shapes.pkl": "44b127a3352520bf3eb636350357b8934fa1cdce44066cf397dea8d4663750b0",
}


class Simple(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Expected a plain list")


def read(folder):
    data = {}
    for filename, expected in DIGESTS.items():
        raw = (folder / filename).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected, "Training file " + filename)
        f = io.BytesIO(raw)
        if filename.endswith(".pth"):
            data[filename] = torch.load(f, map_location="cpu", weights_only=True)
        else:
            data[filename] = Simple(f).load()
    return data


def prepare(folder=TRAIN):
    data = read(folder)
    shape = data["shapes.pkl"]
    lengths = torch.tensor(data["seq_lengths.pkl"])
    n = 7200
    require(
        set(shape) == set(LABELS[:4]) and len(shape) == n and lengths.max() == 246, "Training set"
    )
    labels = np.array([LABELS.index(s) for s in shape])
    x = data["states.pth"].float()
    u = data["rel_actions.pth"].float() / 100
    v = data["velocities.pth"].float()
    trig = torch.stack([x[..., 4].cos(), x[..., 4].sin()], -1)
    com = x[..., 2:4] + rot(torch.tensor(COM[labels], dtype=torch.float32)[:, None], trig)
    boxes = torch.tensor(CENTERED[labels], dtype=torch.float32)
    z = torch.cat([x[..., :2], com, trig, v], -1)
    valid = torch.arange(245)[None] + 1 < lengths[:, None]
    j, t = torch.where(valid)
    a, b = z[j, t], z[j, t + 1]
    cmd = u[j, t]
    train = j % 10 != 0
    # Regression on individual physical commands. Axes share their gains.
    lhs = torch.stack([cmd[train] * 100, a[train, 6:8]], -1).reshape(-1, 2)
    rhs = torch.stack([b[train, :2] - a[train, :2], b[train, 6:8]], -1).reshape(-1, 2)
    response = torch.linalg.lstsq(lhs.double(), rhs.double()).solution.float()
    require((lhs @ response - rhs).abs().max() < 0.001, "Invalid pusher response")
    require(len(a) == 888277 and torch.isfinite(a).all(), "Training count")
    # Sample both contacts and near misses. Score the untouched validation split.
    geometry = boxes[j]
    return (a, b, cmd, geometry), train, response
