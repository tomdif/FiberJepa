"""Regenerate the first 25 Cube commands and compare to the recorded demonstrator.

The target actions are used only for scoring. The policy sees the two images
and its five preceding actions. It never receives the index, grade or target.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from experiments.transfer.records import read, require, sha

PANEL = {"official": (0, 1, 42), "lewm": (42,), "test": (42,), "audit": (42,)}
SIZES = {"official": 100, "lewm": 50, "test": 300, "audit": 1000}
METHODS = {
    "fiber": ("neural", 2),
    "unprojected": ("neural", 0),
    "aligned": ("aligned", 0),
    "inverse": ("inverse", 0),
}
SEEDS = (0, 42, 3072)
DEST = Path("results/cube-commands")


def stem(arm, seed, split, ev):
    return f"{arm}_s{seed}_{split}_e{ev}"


def hash_actions(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f4").tobytes()).hexdigest()


def prefix(pred, hit):
    padded = np.zeros((50, 5), dtype="<f4")
    end = min(25, hit or 50)
    padded[:end] = pred[:end]
    return padded


def make_inputs(db, split, ev):
    import cv2

    rows = db.episodes.sample(split, None, ev, 25)
    require(len(rows) == SIZES[split], "Panel count")
    require(not np.isin(db.episodes.ep[rows], db.episodes.train).any(), "Training overlap")

    def frames(ids):
        return np.stack(
            [cv2.resize(z, (112, 112), interpolation=cv2.INTER_AREA) for z in db.frames(ids)]
        )

    current, goal = frames(rows), frames(rows + 25)
    past = db.histories(rows)
    return rows, current, goal, past


def recover(db, inputs, records, dest, arm, seed, split, ev, device):
    import torch

    from fiber.evaluate import solve_batch
    from fiber.neural import NeuralPolicy

    rows, current, goal, past = inputs
    name = stem(arm, seed, split, ev)
    r = read(records / (name + ".json"))
    family, iters = METHODS[arm]
    path = Path(f"models/{family}_cube_{seed}.pt")
    require(sha(path) == r["policy"]["ckpt"], name)
    require([o["row"] for o in r["outcomes"]] == rows.tolist(), name)
    policy = NeuralPolicy(path, device=device, iters=iters)
    require(policy.meta["seed"] == seed and r["policy"]["iters"] == iters, name)
    batch = r["batch"]
    require(batch == 5 and r["history"] and r["commit"] == r["offset"] == 25, "Condition")
    count = extra = 0
    preds = []
    executed = []
    for i in range(0, len(rows), batch):
        sl = slice(i, i + batch)
        frames = [torch.as_tensor(v[sl], device=device) for v in (current, goal, past)]
        new = policy.net.policy(*frames, policy.n, policy.strength, policy.iters).cpu().numpy()
        grades = r["outcomes"][sl]
        other = None
        for k, g in enumerate(grades):
            hit = g["first_hit"]
            u = prefix(new[k], hit)
            if not (0 < hit <= 25):
                extra += 1
                if other is None:
                    other, _ = solve_batch(policy, db, rows[sl], ev + i, save_actions=True)
                more = other[k]
                require(
                    more["first_hit"] == hit
                    and np.array_equal(u[:25], np.asarray(more["actions"][:25], dtype="<f4")),
                    name,
                )
                u[: hit or 50] = more["actions"]
            same = hash_actions(u) == g["actions_sha256"]
            if not same and 0 < hit <= 25:
                raise ValueError(f"{name} first-block commands differ on row {g['row']}")
            count += int(same)
            executed.append(u)
        preds.append(new)
    pred = np.concatenate(preds, axis=0)
    require(pred.shape == (len(rows), 25, 5) and np.isfinite(pred).all(), name)
    # Read the expert continuation after all policy calls have finished.
    target = db.act[rows[:, None] + np.arange(25)]
    error = pred.astype(float) - target
    mae = np.abs(error).mean(axis=1)
    mse = (error**2).mean(axis=1)
    first = np.abs(error[:, 0])
    # A replan sees a new render whose pixels can vary across resets. Never
    # substitute its action hash or grade for the original evaluator's record.
    if extra:
        print(name, "replanned", extra, "digest differences", len(rows) - count, flush=True)
    file = dest / (name + ".npz")
    with file.open("xb") as f:
        np.savez_compressed(
            f,
            rows=rows,
            proposed=pred,
            executed=np.stack(executed),
            mae=mae,
            mse=mse,
            first_abs=first,
            expert_sha256=np.array([hash_actions(a).encode() for a in target]),
        )
    print(name, count, "command digests, MAE", round(float(mae.mean()), 6), flush=True)


def main(args):
    import cv2
    import torch

    from fiber.data import Archive

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    with Archive("cube") as db, torch.inference_mode():
        for split in args.splits:
            for ev in PANEL[split]:
                batch = None
                for arm in METHODS:
                    for seed in SEEDS:
                        dest = args.out / (stem(arm, seed, split, ev) + ".npz")
                        if dest.exists():
                            continue
                        if batch is None:
                            batch = make_inputs(db, split, ev)
                        recover(
                            db, batch, args.records, args.out, arm, seed, split, ev, args.device
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=Path("results/cube"))
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--device", default="cuda")
    p.add_argument("--splits", nargs="+", choices=PANEL, default=list(PANEL))
    main(p.parse_args())
