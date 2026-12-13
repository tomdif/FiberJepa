"""Load and separate the observed option features from simulated outcomes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from experiments.transfer.records import read, require, sha
from fiber.branch.features import observed
from fiber.branch.model import INPUTS

from .opportunity import Project, labels
from .practice import GROUPS, LEARN, ROOT, valid


def load_group(folder, j, receipt):
    p = folder / f"fork{j:04d}.npz"
    require(receipt == dict(group=j, train=j < LEARN, sha256=sha(p)), "Practice tree integrity")
    with np.load(p, allow_pickle=False) as f:
        data = dict(f)
    valid(data, j)
    return data


def block(rows, device):
    d = {k: torch.as_tensor(np.concatenate([r[k] for r in rows]), device=device) for k in rows[0]}
    data = labels(d)
    data["feats"] = observed(*[d[k] for k in ("x", "g", "boxes", "offset", "plan", "forecast")])
    require(data["feats"].shape[-1] == INPUTS, "Feature length")
    data["terminal"] = d["forecast"][:, :, 4].contiguous()
    data["goal"] = d["g"]
    data["offset"] = d["offset"]
    data["score"] = d["cost"]
    data["source"] = d["source"]
    return data


@torch.no_grad()
def load(directory=ROOT, device="cpu", learn=LEARN, held=GROUPS - LEARN):
    directory = Path(directory)
    manifest = read(directory / "index.json")
    require(1 <= learn <= LEARN and 0 <= held <= GROUPS - LEARN, "Split")
    require(held == 0 or len(manifest) == GROUPS, "Validation schedule")

    def get(start, n):
        packed = []
        for j in range(start, start + n, 8):
            rows = [load_group(directory, i, manifest[i]) for i in range(j, min(start + n, j + 8))]
            packed.append(block(rows, device))
        return {k: torch.cat([v[k] for v in packed]) for k in packed[0]}

    curves = get(0, learn)
    check = get(LEARN, held) if held else None
    # Double-precision PCA on the training subset only. Each distinct prefix
    # appears once. A duplicate's independent continuation bank is discarded.
    projection = Project().to(device)
    projection.fit(curves["field"][curves["valid"]])
    for part in (curves, check):
        if part:
            part["latent"] = projection(part["field"])
            require(all(torch.isfinite(y).all() for y in part.values()), "Invalid labels")
    return curves, check, projection
