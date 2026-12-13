"""Pair order, visible measurements and optional training labels."""

from __future__ import annotations

import numpy as np
import torch

from experiments.slip.data import BLOCK
from experiments.tempo.tournament import FOLDER, LANES, STEPS
from experiments.transfer.records import read, require, sha

from .cache import DEST, SPLITS, TIMES, K, R
from .collect import DEST as FIELDS

PX = 224.0 / 512.0


def field_targets(field):
    """Time-integrated contact response of the alternative path, by sector."""
    norm = field.new_tensor([1000.0, 300.0, 300.0, 30000.0])
    bins = field.cumsum(-3)[..., [h - 1 for h in TIMES], :, :] / norm
    total = bins.sum(-2, keepdim=True)
    return (bins.asinh().flatten(-2), (total.asinh().expand_as(bins) / (8**0.5)).flatten(-2))


def image_xy(x):
    return (x + 0.5) * PX - 0.5


def physical(tip, pose):
    a = pose[..., 2:3]
    return torch.cat((image_xy(tip), image_xy(pose[..., :2]), a.cos(), a.sin()), -1)


def additional(folder, path, count, device, score, n_grips):
    # Group by lane, then horizon, then trajectory. Preserve the order from
    # experiments.slip.data.sequence. Only evaluation reads exact pose.
    with np.load(path, allow_pickle=False) as pack:

        def a(k):
            return torch.as_tensor(pack[k], device=device, dtype=torch.float32)

        def layout(x):
            return x.view(n_grips * LANES, R, K, -1).transpose(1, 2).flatten(0, 1)

        field = a("field")
        require(field.shape == (n_grips, LANES * R, STEPS, 8, 4), "Sector layout")
        sector, total = field_targets(field)
        table = dict(sector=layout(sector), total=layout(total))
        if score:
            steps = [h - 1 for h in TIMES]
            true = physical(a("finger")[..., steps, :], a("pose")[..., steps, :])
            impulse = a("impulse").cumsum(-2)[..., steps, :]
            with np.load(folder / path.name, allow_pickle=False) as source:
                goal = torch.as_tensor(source["goal"][::R], device=device, dtype=torch.float32)
            target = a("goal")[::R]

            def spread(z):
                return z[None, :, None].expand(n_grips, -1, K, -1).reshape(-1, 6)

            table.update(
                truth=layout(true),
                contact=layout(impulse),
                goal=spread(goal),
                exact=spread(physical(target[:, :2], target[:, 2:])),
            )
            # Exact pose grading uses the original simulation units in float64.
            table.update(
                board=layout(a("pose")[..., steps, :]),
                target=target[None, :, None, 2:].expand(n_grips, -1, K, -1).reshape(-1, 3),
            )
    require(all(len(v) == count for v in table.values()), "Unexpected horizon count")
    return table


def stack(items):
    return {k: torch.cat([d[k] for d in items], 0) for k in items[0]}


def load(
    split,
    device,
    score=False,
    ground=True,
    dest=DEST,
    fields=FIELDS,
    folder=FOLDER,
    groups=None,
    n_grips=5,
):
    groups = SPLITS[split] if groups is None else groups
    hashes = read(dest / f"{split}.json")
    require(list(map(int, hashes)) == list(groups[::BLOCK]), "Cache order")
    rows = []
    for j in groups[::BLOCK]:
        name = dest / f"cache{j:04d}.pt"
        require(sha(name) == hashes[str(j)], "Cache digest")
        rows.append(torch.load(name, map_location=device, weights_only=True))
    data = stack(rows)
    del rows
    count = n_grips * LANES * K
    require(len(data["initial"]) == len(groups) * count, "Group count")
    if ground or score:
        checks = {v["id"]: v["sha256"] for v in read(fields / "index.json")}
        extra = []
        for j in groups:
            path = fields / f"set{j:04d}.npz"
            require(sha(path) == checks[j], "Field digest")
            extra.append(additional(folder, path, count, device, score, n_grips))
        data.update(stack(extra))
    valid = data["common"] < data["horizon"][:, None, None]
    require(not valid.diagonal(dim1=1, dim2=2).any(), "Self-pair included")
    data["valid"] = valid
    return data
