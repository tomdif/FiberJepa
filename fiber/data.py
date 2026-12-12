"""Dataset, split and evaluation boundary. No simulator state enters the policy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

DEFAULT_PREFIX = {"pusht": 550000, "tworoom": 920809, "reacher": 110000, "cube": 400000}
TASKS = tuple(DEFAULT_PREFIX)
SEEDS = (0, 42, 3072)
EVAL_SEEDS = (0, 1, 42)
FILE_NAMES = {
    "pusht": "pusht_expert_train.h5",
    "tworoom": "tworoom.h5",
    "cube": "ogbench/cube_single_expert.h5",
    "reacher": "dmc/reacher_random.h5",
}


@dataclass
class Episodes:
    lengths: np.ndarray
    prefix: int
    task: str

    def __post_init__(self):
        self.lengths = self.lengths.astype(np.int64)
        self.offsets = np.r_[0, self.lengths.cumsum()[:-1]]
        self.n = int(self.lengths.sum())
        self.ep = np.repeat(np.arange(len(self.lengths), dtype=np.int32), self.lengths)
        self.st = (np.arange(self.n) - self.offsets[self.ep]).astype(np.int32)
        self.left = (self.lengths[self.ep] - 1 - self.st).astype(np.int32)
        self.legacy_hold = np.zeros(len(self.lengths), bool)
        self.legacy_hold[
            np.random.default_rng(123).choice(
                len(self.lengths), len(self.lengths) // 10, replace=False
            )
        ] = True
        ban = np.zeros(len(self.lengths), bool)
        if self.task == "pusht":
            ban |= self.legacy_hold
        for d in (25, 50, 75):
            candidates = np.flatnonzero(self.left >= d)
            for seed in EVAL_SEEDS:
                for n in [50, 100] if d == 25 else [50]:
                    ban[self.ep[self.public(n, seed, d, candidates)]] = True
            if d == 25:
                ban[self.ep[self.public(500, 42, d, candidates)]] = True
        full = self.offsets + self.lengths <= min(self.prefix, DEFAULT_PREFIX[self.task])
        available = np.flatnonzero(full & ~ban & (self.lengths >= 31))
        order = np.random.default_rng(481516).permutation(available)
        n = min(300, len(order) // 6)
        self.test = order[:n]
        self.val = order[n : n * 2]
        self.train = order[n * 2 :]
        self.train_mask = np.zeros(len(self.lengths), bool)
        self.train_mask[self.train] = True
        self.ban = ban
        # Confirmation episodes for engineering changes made after V1.
        # The fixed original prefix, not a future training limit, sets the split.
        if self.task == "tworoom":
            pool = ban.copy()
            for d in (25, 50, 75, 100):
                candidates = np.flatnonzero(self.left >= d)
                for seed in EVAL_SEEDS:
                    for count in (50, 100):
                        if len(candidates) > count:
                            pool[self.ep[self.public(count, seed, d, candidates)]] = False
        else:
            pool = (self.offsets >= DEFAULT_PREFIX[self.task]) & ~ban
            if self.task == "cube":
                pool[9800:] = False
        outside = np.flatnonzero(pool & (self.lengths >= 31))
        reserved = np.random.default_rng(942776).permutation(outside)
        n2 = min(1000, len(reserved) if self.task == "tworoom" else len(reserved) // 2)
        self.audit = reserved[:n2]
        self.extra = reserved[n2 : n2 + 1000]
        self.reserve = reserved[2000:4000] if self.task == "pusht" else reserved[:0]
        self.study = reserved[4000:5500] if self.task == "pusht" else reserved[:0]
        if self.prefix > DEFAULT_PREFIX[self.task]:
            full = self.offsets + self.lengths <= self.prefix
            allowed = full & ~ban & (self.lengths >= 31)
            allowed[
                np.r_[self.val, self.test, self.audit, self.extra, self.reserve, self.study]
            ] = False
            self.train = np.flatnonzero(allowed)
            self.train_mask[:] = False
            self.train_mask[self.train] = True

    def public(self, n=50, seed=42, d=25, valid=None):
        """Match lucas-maes/le-wm eval.py, including final-row exclusion."""
        valid = np.flatnonzero(self.left >= d) if valid is None else valid
        pick = np.random.default_rng(seed).choice(len(valid) - 1, size=n, replace=False)
        return np.sort(valid[pick])

    def sample(self, split, n=None, seed=42, d=25):
        if split in ("lewm", "official"):
            return self.public(n or (50 if split == "lewm" else 100), seed, d)
        if split == "legacy":
            assert self.task == "pusht" and d > 5
            valid = np.flatnonzero(self.legacy_hold[self.ep] & (self.st >= 5) & (self.left >= d))
            return np.sort(np.random.default_rng(1000).choice(valid, 100, replace=False))[:n]
        if split not in ("train", "val", "test", "audit", "extra", "reserve", "study"):
            raise ValueError(split)
        a = getattr(self, split)
        a = a[self.lengths[a] > d]
        if n is not None and n > len(a):
            raise ValueError(f"{split} has only {len(a)} eligible episodes")
        a = a[:n]
        return self.offsets[a] + np.random.default_rng(seed).integers(0, self.lengths[a] - d)

    def windows(self, horizon, history=0, split="train"):
        eps = getattr(self, split)
        stop = self.prefix
        ok = (
            np.isin(self.ep[:stop], eps)
            & (self.left[:stop] >= horizon)
            & (self.st[:stop] >= history)
        )
        return np.flatnonzero(ok)

    def previous_actions(self, act, rows, count=5):
        rows = np.asarray(rows)
        offsets = np.arange(-count, 0)
        idx = rows[:, None] + offsets
        pad = self.st[rows, None] + offsets < 0
        return np.where(pad[:, :, None], 0.0, act[np.maximum(idx, 0)]).astype(np.float32)


class Archive:
    def __init__(self, task, root="data", prefix=None):
        self.task = task
        root = Path(root)
        self.path = root / FILE_NAMES[task]
        self.keep = None
        if not self.path.exists():
            self.path = root / (task + ".sparse.h5")
            self.keep = np.load(root / (task + ".chunks.npy"))
        self._f = h5py.File(self.path, "r", rdcc_nbytes=32 << 20)
        self.p = self._f["pixels"]
        self.episodes = Episodes(self._f["ep_len"][:], prefix or DEFAULT_PREFIX[task], task)
        assert np.array_equal(self.episodes.offsets, self._f["ep_offset"][:])
        assert self.episodes.n == len(self.p)
        self.act = np.nan_to_num(self._f["action"][:].astype(np.float32))

    def frames(self, rows):
        r = np.asarray(rows, dtype=np.int64)
        if r.ndim != 1 or (r < 0).any() or (r >= len(self.p)).any():
            raise IndexError("invalid row")
        if self.keep is not None and not self.keep[r // 100].all():
            raise IndexError("uncached pixels, use the complete dataset or rebuild the cache")
        order = np.argsort(r)
        return np.stack([self.p[int(i)] for i in r[order]])[np.argsort(order)]

    def prefix_blocks(self, stop=None, chunk=100):
        stop = stop or self.episodes.prefix
        if self.keep is not None and not self.keep[: (stop + 99) // 100].all():
            raise IndexError("prefix includes missing pixel chunks")
        for i in range(0, stop, chunk):
            yield i, self.p[i : min(i + chunk, stop)]

    def histories(self, rows, count=5):
        return self.episodes.previous_actions(self.act, rows, count)

    def configure(self, env, row, d, seed):
        """Simulator initialization only. Never returned to the model."""
        h = self._f
        env.reset(seed=int(seed))
        if self.task in ("tworoom", "pusht"):
            key = "proprio" if self.task == "tworoom" else "state"
            env._set_state(h[key][row])
            env._set_goal_state(h[key][row + d])
        else:
            env.set_state(h["qpos"][row], h["qvel"][row])
            if self.task == "reacher":
                env.set_target_qpos(h["qpos"][row + d])
            else:
                env.set_target_pos(
                    0, h["privileged_block_0_pos"][row + d], h["privileged_block_0_quat"][row + d]
                )

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
