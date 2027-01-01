"""Shared Integral model with detour pairs drawn more often.

Traces of the 900 public Strict PushT episodes of the sixteen-fold fits show how the 139 failures
end: the agent reaches its own goal position, loses contact and stays, with the block still off
(median 13 px, 10 degrees in the near misses); the block does not move in the last 20 of 50 steps in
about four of five failures. In the replay, a goal 5 to 29 steps ahead has the agent already at its
goal position with the block displaced in 0.4% of pairs. Here a share of each batch is redrawn in
favor of pairs where the commands over the gap cancel while the image changes. The rule reads
commands and images only and is the same for every replay. Network, loss, optimizer, seeds and
inference inputs are those of omni_v12_integral at the four-fold schedule.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_control as core
from . import omni_v12_integral as base
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_pfi_split import SEEDS

FACTOR = 4
UPDATES = FACTOR * 9600
SNAPSHOTS = [19200, 38400]
ROOT = Path("/workspace/fiber_detour/fit")
SHARE = 0.2
DRAWS = 8
PROTOCOL = (
    "Registered before any score: for one fifth of each batch, draw eight candidate (start, gap) pairs "
    "in the sampled episode and keep the one with the largest product of image change (mean absolute "
    "difference on a four-fold subsampled frame) and one minus the ratio of the norm of the summed "
    "commands to the summed command norms over the gap. Four-fold schedule; compare on the same "
    "development starts with the standard four-fold run at equal updates. Lost successes are reported. "
    "No public evaluation unless development improves."
)
seen = dict(n=0, kept=0.0, pool=0.0)


def batch(cache, rng, model, n, dev, goal_max, history_drop, arrival=0.0, layout=None):
    images, actions = cache
    k, h = model.chunk, model.history
    if layout is None:
        eps = rng.integers(len(images), size=n)
        t = rng.integers(0, images.shape[1] - goal_max, size=n)
    else:
        offsets, lengths = layout
        eps = rng.integers(len(lengths), size=n)
        t = rng.integers(0, lengths[eps] - goal_max)
    gap = rng.integers(k, goal_max + 1, size=n)
    gap[rng.random(n) < 0.35] = min(25, goal_max)
    if arrival:
        near = rng.random(n) < arrival
        gap[near] = rng.integers(0, k, size=near.sum())
    for i in np.flatnonzero(rng.random(n) < SHARE):
        e = eps[i]
        size = images.shape[1] if layout is None else lengths[e]
        ct = rng.integers(0, size - goal_max, size=DRAWS)
        cg = rng.integers(k, goal_max + 1, size=DRAWS)
        idx = ct[:, None] + np.arange(goal_max)[None]
        ends = np.stack((ct, ct + cg), 1)
        if layout is None:
            row = np.full((DRAWS, 1), e)
            act, im = actions[row, idx], images[row, ends]
        else:
            act, im = actions[offsets[e] + idx], images[offsets[e] + ends]
        act = np.asarray(act, np.float32) * (np.arange(goal_max)[None] < cg[:, None])[..., None]
        straight = np.linalg.norm(act.sum(1), axis=-1) / (np.linalg.norm(act, axis=-1).sum(1) + 1e-6)
        im = np.asarray(im)[:, :, ::4, ::4].astype(np.int16)
        change = np.abs(im[:, 0] - im[:, 1]).mean((1, 2, 3))
        j = int(np.argmax((1 - straight) * change))
        t[i], gap[i] = ct[j], cg[j]
        seen["n"] += 1
        seen["kept"] += float(straight[j])
        seen["pool"] += float(straight.mean())
    grid = np.stack((t, t + k, t + gap), axis=1)
    prev_idx = t[:, None] + np.arange(-h, 0)[None]
    y = t[:, None] + np.arange(k)[None]
    if layout is None:
        obs = images[eps[:, None], grid]
        prev = actions[eps[:, None], np.maximum(0, prev_idx)].copy()
        future = actions[eps[:, None], y]
    else:
        base_row = offsets[eps, None]
        obs = images[base_row + grid]
        prev = actions[base_row + np.maximum(0, prev_idx)].copy()
        future = actions[base_row + y]
    prev[prev_idx < 0] = 0
    prev[rng.random(n) < history_drop] = 0
    desired = future.copy()
    desired[np.arange(k)[None] >= gap[:, None]] = 0.0
    return tuple(
        torch.from_numpy(np.ascontiguousarray(x)).to(dev, non_blocking=True)
        for x in (obs, prev, future, desired)
    )


def configure():
    assert (base.UPDATES, base.BATCH, base.SNAPSHOTS[-1]) == (9600, 128, 9600)
    base.UPDATES = UPDATES
    base.SNAPSHOTS = SNAPSHOTS
    base.ROOT = ROOT
    core.batch = batch


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", choices=SEEDS, nargs="+", type=int, default=SEEDS)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    configure()
    ROOT.mkdir(parents=True, exist_ok=True)
    spec = dict(
        code=file_digest(Path(__file__)),
        parent=file_digest(Path(base.__file__)),
        factor=FACTOR,
        updates=UPDATES,
        snapshots=SNAPSHOTS,
        batch=base.BATCH,
        protocol=PROTOCOL,
        share=SHARE,
        draws=DRAWS,
    )
    note = ROOT / "extend.json"
    if note.exists():
        assert read(note) == spec
    else:
        save_json(note, spec)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.11)
    torch.backends.cudnn.allow_tf32 = True
    replay = [base.data(t) for t in base.TASKS]
    if a.check:
        rng = np.random.default_rng(0)
        probe = argparse.Namespace(chunk=5, history=5)
        for name, (fn, cache, layout) in zip(base.TASKS, replay, strict=True):
            seen.update(n=0, kept=0.0, pool=0.0)
            for _ in range(40):
                fn(cache, rng, probe, 32, "cpu", 30, 0.45, 0.07, layout)
            print(name, seen["n"], round(seen["kept"] / seen["n"], 3), round(seen["pool"] / seen["n"], 3), flush=True)
        raise SystemExit
    for s in a.fit:
        base.train(replay, "integral", s)
