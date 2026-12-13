"""Collect extra *training* paths, varying the approach speed and the exit.

Generate all inputs from eligible demonstrations. A private array of archived
reset vectors is used only by the simulator. Store RGB targets actually reached
by the new requests. No simulator reward, pose label or test example is used
for fitting or selection of training examples.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from fiber.shared.interface import images
from fiber.shared.tracker import load

from .data import TASKS, check, digest, signature
from .loop_actions import extend
from .partition import training
from .prior_fit import CACHE, FOLDER, Pool
from .rare import features
from .transcript import DOCS, emit, read
from .transfer import pool, setup

DIR = Path("scratch/loops")
STARTS = DIR / "resets.npz"
SOURCE = DIR / "inputs.npz"
DOC = DOCS / "hindsight"
INDEX = DOC / "draw.json"
SEED = 617554
GROUPS = 64
SIZE = 2048
N = GROUPS * SIZE
SOURCES = (15, 25, 40, 50, 60, 75)
HORIZONS = (15, 20, 25, 30, 40, 50, 60, 75)
WIDTH = max(HORIZONS)
TASK = "pusht"


def store(path, values):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            check(
                set(f.files) == set(values)
                and all(np.array_equal(v, f[k]) for k, v in values.items()),
                "Different data",
            )
    else:
        temp = path.with_suffix(".tmp")
        with temp.open("xb") as f:
            np.savez_compressed(f, **values)
        temp.rename(path)


def unpack(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def resets():
    """Extract simulator initializations for the permitted training rows, never observations."""
    from fiber.data import Archive

    from .data import rows_for

    with Archive(TASK) as db:
        ep = db.episodes
        episodes = np.sort(training(TASK, ep))
        rows, valid = rows_for(ep, episodes)
        audit = torch.load(FOLDER / "shared_full_0.pt", map_location="cpu", weights_only=True)[
            "data"
        ][TASK]
        check(
            signature(episodes) == audit["episode_ids"]
            and signature(rows) == audit["source_rows"]
            and signature(rows[valid]) == audit["window_rows"],
            "Unmatched training set",
        )
        for key in ("val", "test", "audit", "extra", "study", "reserve"):
            check(not np.intersect1d(getattr(ep, key), episodes).size, "Ineligible source")
        check(not ep.ban[episodes].any(), "Excluded episode")
        state = db._f["state"][: int(rows.max() + 1)][rows]
        check(state.shape == (len(rows), 7) and np.isfinite(state).all(), "Reset schema")
        store(STARTS, dict(rows=rows, episode=ep.ep[rows], pose=state))
        print(len(episodes), len(rows), digest(STARTS))


@torch.inference_mode()
def choose(rng):
    """Use the first frozen training encoder for the common sampling distribution."""
    f = FOLDER / "mobility_0.pt"
    params = torch.load(f, map_location="cpu", weights_only=True)
    roles = load(f)[0].lens.roles.requires_grad_(False).eval()
    dataset = Pool(roles, params, FOLDER / "shared_full_0.pt", 0, "cpu")
    local = TASKS.index(TASK)
    base = sum(dataset.audit[t]["frames"] for t in TASKS[:local])
    ids = []
    lengths = []
    audit = {}
    for i, n in enumerate(SOURCES):
        audit[str(n)] = {}
        for t, src in zip(TASKS, dataset.sets[n], strict=True):
            cos, reach, trust = features(dataset.track[src], dataset.track[src + n])
            keep = (trust > 0.5) & (cos < 0.9)
            audit[str(n)][t] = int(keep.sum())
            if not keep.any():
                continue
            check(t == TASK, "A new simulator adapter is required for another active task")
            where = src[keep].numpy() - base
            # Tilt toward substantial effects without using state or success labels.
            weights = (1.0 - cos[keep].numpy().astype(float)) ** 1.5
            indices = rng.choice(where, size=(N + i) // len(SOURCES), p=weights / weights.sum())
            ids.append(indices)
            lengths.append(np.full(len(indices), n, dtype=int))
    order = rng.permutation(N)
    check(sum(map(len, ids)) == N, "Grid")
    return np.concatenate(ids)[order], np.concatenate(lengths)[order], audit


def prepare():
    rng = np.random.default_rng(SEED)
    ids, n, audit = choose(rng)
    resets = unpack(STARTS)
    with np.load(CACHE / (TASK + ".npz"), allow_pickle=False) as f:
        check(np.array_equal(f["rows"], resets["rows"]), "Archived resets")
        a = f["actions"][:, :2]
    check(
        ids.min() >= 0
        and (ids + n).max() < len(a)
        and np.array_equal(resets["episode"][ids], resets["episode"][ids + n])
        and np.array_equal(resets["rows"][ids + n], resets["rows"][ids] + n),
        "Episode boundary",
    )
    # More short trajectories. The control learner receives only their actual lengths.
    length = rng.choice(HORIZONS, N, p=[0.05, 0.10, 0.25, 0.15, 0.15, 0.10, 0.10, 0.10])
    leg = np.maximum(3, np.rint(rng.uniform(0.20, 0.47, N) * length).astype(int))
    fraction = np.where(rng.random(N) < 0.6, 1.0, rng.uniform(-0.2, 1.3, N))
    bow = np.where(rng.random(N) < 0.2, 0, rng.uniform(-5, 5, N))
    commands = np.zeros((N, WIDTH, 2), dtype="<f4")
    for duration in SOURCES:
        for total in HORIZONS:
            mask = (n == duration) & (length == total)
            for q in np.unique(leg[mask]):
                i = np.flatnonzero(mask & (leg == q))
                logged = a[ids[i, None] + np.arange(duration)]
                commands[i, :total] = extend(logged, total, q, fraction[i], bow[i])
    check(np.isfinite(commands).all() and np.max(np.abs(commands)) <= 1, "Requests")
    data = dict(ids=ids, n=n, length=length, commands=commands, rows=resets["rows"][ids])
    store(SOURCE, data)
    emit(
        INDEX,
        dict(
            seed=SEED,
            paths=N,
            total=int(length.sum()),
            unique_rows=len(np.unique(ids)),
            episodes=len(np.unique(resets["episode"][ids])),
            choices=audit,
            resets={k: signature(v) for k, v in resets.items()},
            hashes={k: signature(v) for k, v in data.items()},
            counts={str(m): int((length == m).sum()) for m in HORIZONS},
        ),
        not INDEX.exists(),
    )
    print(N, int(length.sum()), digest(INDEX))


def inputs():
    manifest = read(INDEX)
    data = unpack(SOURCE)
    check({k: signature(v) for k, v in data.items()} == manifest["hashes"], "Sampling")
    return data


def simulate(groups):
    data = inputs()
    original = unpack(STARTS)
    check({k: signature(v) for k, v in original.items()} == read(INDEX)["resets"], "Initialization")
    with pool(TASK, 1) as envs:
        env = envs[0]
        for j in groups:
            start = time.monotonic()
            rgb = np.empty((SIZE, 2, 112, 112, 3), dtype=np.uint8)
            for local, i in enumerate(range(j * SIZE, (j + 1) * SIZE)):
                state = original["pose"][data["ids"][i]]
                # The native setter integrates a physics step, so a moving
                # start need not reproduce the old archive frame. Both images
                # here come from the same new rollout, including the first.
                initial = dict(state=state.copy(), goal_state=state.copy())
                env.reset(seed=SEED + i, options=initial)
                before = env.render().copy()
                if not local:
                    env.reset(
                        seed=SEED + i, options=dict(state=state.copy(), goal_state=state.copy())
                    )
                    check(np.array_equal(before, env.render()), "Unstable render on repeated reset")
                for u in data["commands"][i, : data["length"][i]]:
                    _, _, _, stop, _ = env.step(u.astype(np.float64))
                    check(not stop, "Truncated")
                rgb[local] = images(np.stack([before, env.render()]))
            store(DIR / f"images_{j:02d}.npz", dict(rgb=rgb))
            print(j, signature(rgb), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("resets", "prepare", "simulate"))
    cli.add_argument("--groups", choices=range(GROUPS), nargs="+", type=int, default=range(GROUPS))
    args = cli.parse_args()
    setup()
    if args.mode == "resets":
        resets()
    elif args.mode == "prepare":
        prepare()
    else:
        simulate(args.groups)
