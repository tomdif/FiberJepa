"""Fresh beam searches on the development cases without a 25-step witness."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.transfer.design import STEPS
from experiments.transfer.records import require

from .beam import ROOT, search
from .boundary import ROOT as PROOFS
from .boundary import START, improve, shoot
from .development import DRAW, inputs, load
from .statistics import grade

WIDTHS = (4096, 8192, 12288)


@torch.no_grad()
def collect(body, cases, ids, group):
    from experiments.transfer.scene import Simulator

    n = len(ids)
    raw = np.zeros((n, len(WIDTHS) + 1, STEPS, 2), np.float32)
    pool = []
    one = Simulator(body, 1, "cuda")
    for i, task in enumerate(ids):
        samples = []
        for k, w in enumerate(WIDTHS):
            seed = 42310000 + group * 1000 + 10 * int(task) + k
            u, branch = search(one, cases[i : i + 1], seed, w, START, probe=True)
            raw[i, k, : len(u["actions"])] = u["actions"]
            samples.append(branch)
        pool.append(torch.cat(samples, 0))
    torch.manual_seed(170042 + group)
    sim = Simulator(body, n, "cuda")
    controls, _ = improve(sim, cases, torch.stack(pool), 120)
    raw[:, -1] = controls.cpu().numpy()
    flat = raw.reshape(-1, STEPS, 2)
    pose, first, end = shoot(
        sim, np.repeat(cases, len(WIDTHS) + 1, axis=0), torch.as_tensor(flat, device="cuda")
    )
    return dict(
        ids=ids,
        actions=raw,
        pose=pose.reshape(*raw.shape[:-1], 3),
        first=first.reshape(*raw.shape[:2]),
        hold=end.reshape(*raw.shape[:2]),
    )


def check(data, ids, body, cases, physical):
    n, m = len(cases), len(WIDTHS) + 1
    require(np.array_equal(ids, data["ids"]), "Missing cases")
    seq = data["actions"]
    require(
        seq.shape == (n, m, STEPS, 2) and np.isfinite(seq).all() and np.abs(seq).max() <= 1,
        "Controls",
    )
    require(data["pose"].shape == (n, m, STEPS, 3) and np.isfinite(data["pose"]).all(), "State")
    truth = np.repeat(cases, m, axis=0)
    pose = data["pose"].reshape(-1, STEPS, 3)
    first, end = grade(truth, body, pose)
    for key, d in [("first", first), ("hold", end)]:
        require(np.array_equal(d.reshape(n, m), data[key]), key)
    if physical:
        from experiments.transfer.scene import Simulator

        replay = shoot(
            Simulator(body, n * m, "cuda"),
            truth,
            torch.as_tensor(seq.reshape(n * m, STEPS, 2), device="cuda"),
        )
        require(np.array_equal(replay[0], pose), "Physical replay")
    return end.reshape(n, m) > 0


def run(directory=ROOT, proof=PROOFS, physical=False, generate=False):
    tic = time.monotonic()
    total = np.zeros(3 + len(WIDTHS), int)
    if generate:
        require(physical, "Verify every generated trajectory")
        directory.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(2)
    for j, (body, tasks) in enumerate(inputs(DRAW)):
        old = load(proof / f"trial{j:02d}.npz")
        ids = old["ids"][old["hold"][:, 0] < 0]
        if not len(ids):
            continue
        cases = tasks[ids]
        dest = directory / f"shape{j:02d}.npz"
        if generate and not dest.exists():
            raw = collect(body, cases, ids, j)
            with dest.with_suffix(".tmp").open("wb") as tmp:
                np.savez_compressed(tmp, **raw)
            dest.with_suffix(".tmp").replace(dest)
        rec = load(dest)
        ok = check(rec, ids, body, cases, physical)
        total += np.r_[len(ids), ok.sum(0), ok.any(1).sum()]
        if physical:
            print(j, total.tolist(), round(time.monotonic() - tic, 1), flush=True)
    require(total[0] == 96, "Incorrect count")
    print(total.tolist())
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--proof", type=Path, default=PROOFS)
    parser.add_argument("--physical", action="store_true")
    parser.add_argument("--generate", action="store_true")
    run(**vars(parser.parse_args()))
