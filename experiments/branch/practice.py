"""Build a training tree on PAARBench's optional training split.

A decision has eight plausible five-command plans. From each resulting
state gather eight more plans, replaying the exact prefix for every trial.
Only the student input fields will be available at deployment. The outcomes
are privileged supervision collected in simulation.
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from experiments.orbit.data import TRAIN, read
from experiments.paarbench.arena import REVISION
from experiments.paarbench.frozen import BASE
from experiments.transfer.records import read as load_json
from experiments.transfer.records import require, sha, write
from fiber.branch.bank import STRIDE, WIDTH, Bank
from fiber.orbit.model import HOME, load
from fiber.orbit.vision import CENTERED, COM, LABELS, ORDER

HERE = Path("experiments/branch")
ROOT = Path("data/branch")
MODEL = HOME / "motion_0.pt"
SEED = 9137683
BATCH = 64
GROUPS = 450
LEARN = 405
LABELS_USED = LABELS[:4]


def setup():
    require(
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE, text=True).strip()
        == REVISION,
        "PAARBench revision",
    )
    subprocess.run(
        ["git", "diff", "--exit-code", "--quiet", "HEAD", "--", "env/pusht"], cwd=BASE, check=True
    )
    files = [
        HERE / "practice.py",
        HERE / "fork.py",
        Path("fiber/branch/bank.py"),
        Path("experiments/orbit/data.py"),
        *(Path("fiber/orbit") / f"{k}.py" for k in ("model", "vision", "planner")),
        MODEL,
    ]
    return dict(
        files={str(p): sha(p) for p in files},
        revision=REVISION,
        seed=SEED,
        groups=GROUPS,
        learn=LEARN,
        batch=BATCH,
        width=WIDTH,
        stride=STRIDE,
    )


def sample(source):
    """Four windows per source video. Hold out the same videos as Orbit."""
    data = read(source)
    rng = np.random.default_rng(SEED)
    pose = data["states.pth"].numpy()
    label = np.array([LABELS.index(k) for k in data["shapes.pkl"]], dtype=np.int32)
    lengths = np.array(data["seq_lengths.pkl"])
    j = np.repeat(np.arange(len(pose)), 4)
    span = rng.integers(5, 26, len(j))
    span[::4] = 25
    i = rng.integers(0, lengths[j] - span)
    raw = np.column_stack([pose[j, i], np.zeros((len(i), 2), dtype=np.float32)]).astype("<f4")
    goal = pose[j, i + span].astype("<f4")
    table = np.column_stack([j, i, span, label[j]]).astype(np.int32)
    perm = np.arange(len(j))
    train = j % 10 != 0
    sel = np.r_[rng.permutation(perm[train]), rng.permutation(perm[~train])]
    require(len(j) == BATCH * GROUPS and train.sum() == BATCH * LEARN, "Split changed")
    return table[sel], raw[sel], goal[sel]


@contextmanager
def simulator(workers):
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(BASE.resolve()), str(Path.cwd())]),
        "SDL_VIDEODRIVER": "dummy",
        "PYGAME_HIDE_SUPPORT_PROMPT": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    cmd = [".venv/bin/python", "-um", "experiments.branch.fork", "--workers", str(workers)]
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=BASE, env=env
    ) as child:

        def simulate(ids, raw, commands, every):
            # Replay all alternatives from the original training reset. Never
            # serialize an intermediate physics engine or discard its contacts.
            n = len(raw)
            k = commands.shape[-2]
            count = int(np.prod(commands.shape[1:-2]))
            header = struct.pack("<III", n * count, k, every)
            start = np.repeat(np.column_stack([ids, raw]), count, axis=0)
            payload = np.column_stack([start, commands.reshape(n * count, k * 2)])
            child.stdin.write(header + payload.astype("<f4").tobytes())
            child.stdin.flush()
            size = n * count * (k + 1) * 7 * 4
            y = child.stdout.read(size)
            require(len(y) == size, "Simulator interprocess transfer")
            return np.frombuffer(y, "<f4").reshape(*commands.shape[:-2], k + 1, 7).copy()

        try:
            yield simulate
        finally:
            child.stdin.close()
        if child.wait() != 0:
            raise RuntimeError("Physics process exited")


def center(obs, idx):
    """Convert the visual origin to the mass-centered frame used by Orbit."""
    a = obs[..., 4:5].astype(float)
    v = COM[idx].reshape(len(idx), *(1,) * (obs.ndim - 2), 2)
    c, s = np.cos(a), np.sin(a)
    offset = np.concatenate(
        [v[..., :1] * c - v[..., 1:] * s, v[..., :1] * s + v[..., 1:] * c], axis=-1
    )
    return np.concatenate([obs[..., :2], obs[..., 2:4] + offset, c, s, obs[..., 5:]], -1).astype(
        "<f4"
    )


def perturb(x, rng):
    x = x.copy()
    noise = rng.standard_normal(x.shape[:-1] + (5,))
    x[..., :4] += noise[..., :4] * [0.32, 0.32, 0.50, 0.50]
    angle = np.arctan2(x[..., 5], x[..., 4]) + 0.012 * noise[..., 4]
    x[..., 4] = np.cos(angle)
    x[..., 5] = np.sin(angle)
    return x


def goals(start, actual, ids):
    x = center(actual, ids)
    period = 2 * np.pi / ORDER[ids]
    turn = (actual[:, 4] - start[:, 4] + 0.5 * period) % period - 0.5 * period + start[:, 4]
    x[:, 4] = np.cos(turn)
    x[:, 5] = np.sin(turn)
    return x


@torch.no_grad()
def tree(j, inputs, bank, simulate, device):
    rows, reset, g = inputs
    ids = rows[:, 3]
    z = np.zeros((len(g), 0, 2), dtype="<f4")
    origin = simulate(ids, reset, z, 61)[:, 0]
    model_x = center(origin, ids)
    model_g = goals(origin, g, ids)
    rng = np.random.default_rng([SEED, j])
    x = perturb(model_x, rng)
    goal = perturb(model_g, rng)
    boxes = CENTERED[ids].astype("<f4")
    offsets = COM[ids].astype("<f4")
    seed = int(rng.integers(1, 2**31))
    torch.manual_seed(seed)

    def propose(v):
        repeat = len(v) // len(g)
        args = [
            v,
            np.repeat(goal, repeat, 0),
            np.repeat(boxes, repeat, 0),
            np.repeat(offsets, repeat, 0),
            [0],
        ]
        plans, y, cost = bank(
            *[torch.as_tensor(q, device=device, dtype=torch.float32) for q in args]
        )
        return plans.cpu().numpy(), y.cpu().numpy(), cost.cpu().numpy()

    plans, y, cost = propose(x)
    prefix = plans[:, :, :STRIDE]
    a = simulate(ids, reset, prefix, 59)
    require((a[:, :, 0] == origin[:, None]).all(), "Prefix reset")
    middle = center(a[:, :, STRIDE], ids)
    next_view = perturb(middle, rng)
    options, _, _ = propose(next_view.reshape(-1, 8))
    more = options[:, :, :STRIDE].reshape(len(g), WIDTH, WIDTH, STRIDE, 2)
    both = np.concatenate([np.broadcast_to(prefix[:, :, None], more.shape), more], -2)
    f = simulate(ids, reset, both, 251)
    require(
        (a[:, :, None] == f[..., : STRIDE + 1, :]).all(), "Restart changed the first five commands"
    )
    end = center(f[..., -1, :], ids)
    return dict(
        source=rows,
        x=x,
        g=goal,
        target=model_g,
        boxes=boxes,
        offset=offsets,
        plan=plans,
        forecast=y,
        cost=cost,
        middle=middle,
        continuations=more,
        end=end,
    )


def valid(r, j):
    shapes = dict(
        source=(4,),
        x=(8,),
        g=(6,),
        target=(6,),
        boxes=(2, 4),
        offset=(2,),
        plan=(WIDTH, 10, 2),
        forecast=(WIDTH, 10, 8),
        cost=(WIDTH,),
        middle=(WIDTH, 8),
        continuations=(WIDTH, WIDTH, STRIDE, 2),
        end=(WIDTH, WIDTH, 8),
    )
    require(set(r) == set(shapes), "Tree fields")
    for k, dims in shapes.items():
        require(r[k].shape == (BATCH, *dims) and np.isfinite(r[k]).all(), k)
    require(
        (np.abs(r["plan"]) <= 1.0).all() and (np.abs(r["continuations"]) <= 1.0).all(), "Actions"
    )
    require((r["cost"][:, 0] == r["cost"].min(1)).all(), "Original best")
    require(((r["source"][:, 0] % 10 != 0) == (j < LEARN)).all(), "Source split")
    require(np.isin(r["source"][:, -1], np.arange(4)).all(), "No shifted shapes")


def run(source, directory, device, workers, count, verify):
    torch.set_num_threads(1)
    tic = time.perf_counter()
    require(1 <= count <= GROUPS, "Groups")
    require(directory != ROOT or count == GROUPS, "Use a different directory for previews")
    directory.mkdir(parents=True, exist_ok=True)
    cfg = setup()
    header = directory / "setup.json"
    if not header.exists() and not verify:
        write(header, cfg)
    require(load_json(header) == cfg, "Setup")
    inputs = sample(source)
    bank = Bank(load(0, device, motion_only=True))
    receipts = []
    with simulator(workers) as sim:
        for j in range(count):
            segment = tuple(v[j * BATCH : (j + 1) * BATCH] for v in inputs)
            f = directory / f"fork{j:04d}.npz"
            if verify or not f.exists():
                r = tree(j, segment, bank, sim, device)
                valid(r, j)
                if not verify:
                    tmp = f.with_suffix(".part")
                    with tmp.open("xb") as fp:
                        np.savez_compressed(fp, **r)
                    tmp.replace(f)
            with np.load(f, allow_pickle=False) as a:
                obj = dict(a)
            valid(obj, j)
            require(np.array_equal(obj["source"], segment[0]), "Source schedule")
            if verify:
                for k, v in r.items():
                    require(np.array_equal(v, obj[k]), f"{k} differs at {j}")
            receipts.append(dict(group=j, train=j < LEARN, sha256=sha(f)))
            if j < 3 or (j + 1) % 10 == 0:
                print(
                    "Batch",
                    j + 1,
                    "of",
                    count,
                    "seconds",
                    round(time.perf_counter() - tic, 2),
                    flush=True,
                )
    ledger = directory / "index.json"
    if ledger.exists() or verify:
        require(load_json(ledger) == receipts, "Ledger")
    else:
        write(ledger, receipts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", type=Path, default=TRAIN)
    cli.add_argument("--directory", type=Path, default=ROOT)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--count", type=int, default=GROUPS)
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
