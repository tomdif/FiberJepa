"""How often does the path learner see a large change of orientation?

Read only the original four training feature caches. Both pose and confidence
are the quantities supplied to the proposal learner. Neither simulator angles
nor outcomes are used here.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from fiber.shared.tracker import load

from .transcript import DOCS, FITS, TASKS, check, emit, read

LENGTHS = (10, 15, 20, 25, 30, 40, 50, 60, 75)

HOME = DOCS / "rare"
RESULT = HOME / "distribution.json"


def features(start, goal):
    cos = (start[:, 4:6] * goal[:, 4:6]).sum(-1).clamp(-1, 1)
    size = start[:, 6].clamp(0.07, 0.5)
    excursion = (goal[:, :2] - start[:, :2]).norm(dim=-1) / size
    weight = (start[:, 8] * goal[:, 8]).clamp_min(0).sqrt()
    return cos, excursion, weight


def distribution(track, ids, n):
    x, y = track[ids], track[ids + n]
    cos, reach, w = features(x, y)
    bins = (torch.acos(cos) * (6 / torch.pi)).long().clamp(0, 5)
    strength = w + 0.002
    visible = w > 0.5
    return dict(
        windows=len(x),
        active=int(visible.sum()),
        bins=torch.bincount(bins[visible], minlength=6).tolist(),
        near=torch.bincount(bins[visible & (reach <= 0.5)], minlength=6).tolist(),
        weight=[
            round(float(v), 6) for v in torch.bincount(bins, weights=strength.double(), minlength=6)
        ],
    )


def make(seed):
    from .data import digest
    from .prior_fit import FOLDER, Pool
    from .prior_fit import LENGTHS as original

    check(LENGTHS == original, "Path lengths")
    path = FOLDER / f"mobility_{seed}.pt"
    ref = torch.load(FOLDER / f"prior_{seed}.pt", map_location="cpu", weights_only=True)[
        "prior_spec"
    ]
    check(ref["parent"] == digest(path), "Incorrect parent")
    parent = torch.load(path, map_location="cpu", weights_only=True)
    roles = load(path)[0].lens.roles.eval().requires_grad_(False)
    pool = Pool(roles, parent, FOLDER / f"shared_full_{seed}.pt", seed, "cpu")
    for task in TASKS:
        for field in ("sha", "frames", "windows"):
            check(pool.audit[task][field] == ref["shapes"][task][field], "Training data mismatch")
    data = {}
    for n in LENGTHS:
        data[str(n)] = {
            t: distribution(pool.track, ids, n) for t, ids in zip(TASKS, pool.sets[n], strict=True)
        }
    return dict(parent=ref["parent"], methods=ref["training"], tables=data)


def summary(doc):
    stats = []
    for seed in FITS:
        for n in LENGTHS:
            cells = doc[str(seed)]["tables"][str(n)]
            check(set(cells) == set(TASKS), "Sources")
            weights = []
            active = large = near = 0
            for task in TASKS:
                q = cells[task]
                check(
                    len(q["bins"]) == len(q["near"]) == len(q["weight"]) == 6
                    and 0 <= sum(q["bins"]) == q["active"] <= q["windows"]
                    and all(0 <= x <= y for x, y in zip(q["near"], q["bins"], strict=True)),
                    "Counts",
                )
                active += q["active"]
                large += sum(q["bins"][4:])
                near += sum(q["near"][4:])
                weights.append(np.asarray(q["weight"]) / q["windows"])
            w = np.sum(weights, 0)
            stats.append(
                (seed, n, active, large, near, round(float(100 * w[4:].sum() / w.sum()), 3))
            )
    return stats


@torch.inference_mode()
def main(mode):
    if mode != "check":
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("highest")
        doc = {str(k): make(k) for k in FITS}
        emit(RESULT, doc, mode == "write")
    for line in summary(read(RESULT)):
        print(*line, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("check", "write", "verify"))
    main(cli.parse_args().mode)
