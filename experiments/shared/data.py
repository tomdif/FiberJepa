"""Pool demonstration windows without passing task identity to the network.

Only training episodes are packed. Every minibatch draws the same number from
each archive and shuffles them together. The five common action coordinates are
the native actuator values, zero-padded on the right. No per-task scale factors.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from fiber.data import DEFAULT_PREFIX, Archive
from scripts.small_rgb import small_rgb

TASKS = ("tworoom", "reacher", "cube", "pusht")
DIM, PAST, SPAN, BLOCK, SIDE = 5, 5, 25, 5, 112


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def pad(u):
    check(u.ndim >= 2 and 1 <= u.shape[-1] <= DIM, "Action width")
    out = np.zeros((*u.shape[:-1], DIM), dtype=np.float32)
    out[..., : u.shape[-1]] = u
    return out


def rows_for(ep, episodes):
    """Exact concatenation of whole source episodes including the last image."""
    length = ep.lengths[episodes]
    index = np.repeat(episodes, length)
    index_in_packed = np.arange(len(index), dtype=np.int64)
    start = np.cumsum(length) - length
    offset = index_in_packed - np.repeat(start, length)
    rows = ep.offsets[index] + offset
    valid = (offset >= PAST) & (offset + SPAN < ep.lengths[index])
    samples = index_in_packed[valid]
    check((rows[samples + SPAN] == rows[samples] + SPAN).all(), "Next episode")
    check((rows[samples - PAST] == rows[samples] - PAST).all(), "Prior episode")
    return rows, samples


def select(task, small=None, *, subset=None):
    with Archive(task) as db:
        ep = db.episodes
        ids = np.sort(ep.train if subset is None else subset(task, ep))
        check(len(np.unique(ids)) == len(ids) and np.isin(ids, ep.train).all(), "Training subset")
        if small is not None:
            ids = ids[:small]
        r, take = rows_for(ep, ids)
        check(not ep.ban[ids].any(), "Public episode in training")
        for split in ("val", "test", "audit", "extra", "study", "reserve"):
            check(not np.intersect1d(getattr(ep, split), ids).size, "Split overlap")
        if small is None and subset is None:
            check(np.array_equal(ep.windows(SPAN, PAST), r[take]), "Training window count")
        actions = pad(db.act[r])
        width = db.act.shape[-1]
        probes = r[np.linspace(0, len(r) - 1, 8).astype(int)]
        rgb = small_rgb(db.frames(probes))
        meta = dict(
            prefix=DEFAULT_PREFIX[task],
            dimensions=width,
            frames=len(r),
            windows=len(take),
            episodes=len(ids),
            episode_ids=signature(ids),
            source_rows=signature(r),
            window_rows=signature(r[take]),
            action_sha256=signature(actions),
            probe_rows=probes.tolist(),
            small_rgb=signature(rgb),
        )
        return r, actions, take, meta


class Mixture:
    """Pack images once for training. Request only goals and actions from logs."""

    def __init__(self, device, small=None, *, subset=None):
        self.device = device
        info = {k: select(k, small, subset=subset) for k in TASKS}
        count = sum(len(r) for r, _, _, _ in info.values())
        print("Packing", count, "training frames", flush=True)
        self.rgb = torch.empty((count, SIDE, SIDE, 3), device=device, dtype=torch.uint8)
        self.actions = torch.empty((count, DIM), device=device)
        self.rows = []
        self.records = {}
        offset = 0
        for task, (r, a, starts, meta) in info.items():
            path = Path(f"data/{task}.rgb{SIDE}_{DEFAULT_PREFIX[task]}.npy")
            x = np.load(path, mmap_mode="r", allow_pickle=False)
            check(
                x.dtype == np.uint8 and x.shape == (DEFAULT_PREFIX[task], SIDE, SIDE, 3),
                "RGB layout",
            )
            check(signature(x[meta["probe_rows"]]) == meta["small_rgb"], "Stale RGB")
            frames = hashlib.sha256()
            for i in range(0, len(r), 4096):
                block = np.ascontiguousarray(x[r[i : i + 4096]])
                frames.update(memoryview(block))
                self.rgb[offset + i : offset + i + len(block)].copy_(torch.from_numpy(block))
            self.actions[offset : offset + len(r)].copy_(torch.from_numpy(a))
            self.rows.append(torch.as_tensor(starts + offset, device=device))
            self.records[task] = dict(**meta, rgb_sha256=frames.hexdigest())
            offset += len(r)
            print("Packed", task, len(starts), flush=True)
        check(offset == count, "Missing rows")
        self.times = torch.arange(0, SPAN + 1, BLOCK, device=device)
        self.steps = torch.arange(-PAST, SPAN, device=device)

    def sample(self, batch):
        check(batch % len(self.rows) == 0, "Equal number per source")
        ids = torch.cat(
            [
                rows[torch.randint(len(rows), (batch // len(self.rows),), device=self.device)]
                for rows in self.rows
            ]
        )
        ids = ids[torch.randperm(batch, device=self.device)]
        rgb = self.rgb[ids[:, None] + self.times]
        u = self.actions[ids[:, None] + self.steps]
        prev = u[:, :PAST] * (torch.rand(batch, 1, 1, device=self.device) >= 0.5)
        return rgb, u[:, PAST:].reshape(batch, SPAN // BLOCK, BLOCK, DIM), prev
