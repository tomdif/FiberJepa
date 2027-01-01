"""Expand temporal coverage on the very same training trajectories.

Store all temporally aligned four-command transitions in GPU memory.
A trajectory's sampling phase is inherited from its earlier 40-step
window, which must be a bitwise subset of the expanded data. Never
sample adjacent rows across an episode boundary.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_response_fit as original
from .omni_v12_cache import file_digest, save_json

data = original.registry
read = data.read
OUT = data.OUT.parent / "coverage"
SOURCES = original.SOURCES


def layout(t, r):
    if t not in data.ORIGINAL:
        return np.zeros(len(r["ids"]), np.int64), np.full(len(r["ids"]), 10, np.int64)
    doc = data.ROOT / t / "index.json"
    assert file_digest(doc) == r["input"]
    idx = read(doc)
    times = np.asarray(idx.get("lengths", [201] * len(idx["splits"]["train"])))[r["rows"]]
    phase = np.asarray(r["starts"]) % 4
    count = (times - 1 - phase) // 4
    assert np.all(count >= 10)
    return phase, count


def expanded(t, r, phase, count, small, actions):
    # Yield flattened, contiguous chunks ordered by episode then time.
    # The terminal frame has no corresponding action, so leave it zero.
    if t not in data.ORIGINAL:
        assert actions.shape[1:3] == (10, 4) and small.shape[1] == 11
        cmd = np.pad(actions, ((0, 0), (0, 1), (0, 0), (0, 0)))
        yield small.reshape(-1, 112, 112, 3), cmd.reshape(-1, 4, cmd.shape[-1])
        return
    src = Path("/dev/shm") / ("omni_v12_" + t)
    if not src.exists():
        src = Path("scratch/v12_additional") / t
    idx = read(data.ROOT / t / "index.json")
    assert read(src / "progress.json") == dict(split=r["input"], processed=len(idx["splits"]["train"]))
    x, u = [np.load(src / (k + ".npy"), mmap_mode="r", allow_pickle=False) for k in ("rgb", "actions")]
    assert x.dtype == np.uint8 and u.dtype == np.float32
    rows = np.asarray(r["rows"])
    off = np.asarray(r["starts"]) // 4
    base = None
    if x.ndim == 4:
        size = np.asarray(idx["lengths"])
        base = size.cumsum() - size
        assert size.sum() == len(x) == len(u)
    for a in range(0, len(rows), 64):
        batch = np.arange(a, min(len(rows), a + 64))
        lengths = count[batch] + 1
        first = lengths.cumsum() - lengths
        ep = np.repeat(batch, lengths)
        j = np.arange(len(ep)) - np.repeat(first, lengths)
        live = j < count[ep]
        tm = phase[ep] + 4 * j
        active = tm[live, None] + np.arange(4)
        cmd = np.zeros((len(ep), 4, u.shape[-1]), np.float32)
        if base is None:
            assert tm.max() < x.shape[1] and active.max() < u.shape[1]
            rgb = x[rows[ep], tm]
            cmd[live] = u[rows[ep[live], None], active]
        else:
            assert (tm < size[rows[ep]]).all() and (active < size[rows[ep[live]], None]).all()
            rgb = x[base[rows[ep]] + tm]
            cmd[live] = u[base[rows[ep[live]], None] + active]
        trial = (first + off[batch])[:, None] + np.arange(11)
        np.testing.assert_array_equal(rgb[trial], small[batch])
        np.testing.assert_array_equal(cmd[trial[:, :10]], actions[batch])
        yield rgb, cmd


def load(device="cuda"):
    path = data.OUT / "plan.json"
    spec = read(path)
    lock = file_digest(path)
    assert spec["code"] == file_digest(Path(data.__file__))
    assert spec["split"] == file_digest(data.SPLIT) and spec["extra"] == file_digest(data.EXTRA)
    registry = spec["registry"]
    assert list(registry) == sum(SOURCES, [])
    layouts = {k: layout(k, r) for k, r in registry.items()}
    size = [sum(len(layouts[k][1]) for k in source) for source in SOURCES]
    count = np.concatenate([c for p, c in layouts.values()])
    begin = (count + 1).cumsum() - (count + 1)
    n = int((count + 1).sum())
    tensor = lambda a: torch.from_numpy(a).to(device)
    rgb = torch.empty(n, 112, 112, 3, dtype=torch.uint8, device=device)
    cmds = torch.zeros(n, 4, 8, dtype=torch.float32, device=device)
    masks = torch.zeros(len(count), 8, device=device)
    offset = row = 0
    stats = {}
    for t, (phase, blocks) in layouts.items():
        r = registry[t]
        meta = data.OUT / (t + ".json")
        record = read(meta)
        file = data.CACHE / (t + ".npz")
        assert record["name"] == t and record["plan"] == lock and file_digest(file) == record["sha"]
        with np.load(file, allow_pickle=False) as z:
            assert z["episode"].tolist() == r["ids"]
            small = z["rgb"]
            actions = z["commands"]
        axes = record["axes"]
        masks[row : row + len(blocks), :axes] = 1.0
        digest = hashlib.sha256()
        low = offset
        outside = 0
        for im, u in expanded(t, r, phase, blocks, small, actions):
            assert im.flags.c_contiguous and im.dtype == np.uint8 and u.shape == (len(im), 4, axes)
            assert np.isfinite(u).all() and u.dtype == np.float32
            digest.update(im)
            digest.update(u)
            outside += int((np.abs(u) > 1).sum())
            rgb[offset : offset + len(im)].copy_(torch.from_numpy(im))
            cmds[offset : offset + len(u), :, :axes].copy_(torch.from_numpy(u.clip(-1.0, 1.0)))
            offset += len(im)
        assert offset - low == (blocks + 1).sum()
        row += len(blocks)
        stats[t] = dict(
            parent=file_digest(meta),
            views=len(phase),
            frames=offset - low,
            blocks=int(blocks.sum()),
            axes=axes,
            clipped=outside,
            sha=digest.hexdigest(),
            phase=phase.tolist(),
            lengths=blocks.tolist(),
        )
        print(t, len(phase), offset - low, outside, flush=True)
    assert row == len(count) and offset == n
    OUT.mkdir(parents=True, exist_ok=True)
    meta = OUT / "plan.json"
    book = dict(
        code=file_digest(Path(__file__)),
        parent=lock,
        groups=SOURCES,
        sizes=size,
        stats=stats,
        frames=n,
        criterion="All aligned four-command transitions from the retained episodes at their original temporal phase. Prove exact inclusion of every old training window within original continuous arrays. Other sources unchanged. Training episodes, public exclusions and evaluation groups remain fixed.",
    )
    if meta.exists():
        assert read(meta) == book
    else:
        save_json(meta, book)
    return (rgb, cmds, masks, tensor(begin), tensor(count)), size, file_digest(meta)


def draw(rgb, cmds, masks, begin, counts, starts, sizes, batch):
    dev = rgb.device
    assert batch % len(starts) == 0
    ids = (
        starts[:, None] + (torch.rand(len(starts), batch // len(starts), device=dev) * sizes[:, None]).long()
    ).flatten()
    limit = counts[ids]
    h = torch.randint(1, 9, (batch,), device=dev)
    h = torch.where(torch.rand(batch, device=dev) < 0.35, 6, h)
    t = (torch.rand(batch, device=dev) * (limit - h + 1)).long()
    cur = begin[ids] + t
    prev = cur - (t > 0).long()
    keep = ((t > 0) & (torch.rand(batch, device=dev) > 0.35)).float()[:, None]
    obs = rgb[torch.stack((prev, cur, cur + 1, cur + h), 1)]
    offsets = torch.arange(8, device=dev)
    future = cmds[cur[:, None] + torch.minimum(offsets, h[:, None] - 1)]
    return obs, cmds[prev], future, masks[ids], keep, h


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.33)
    a, size, lock = load()
    print("sealed", lock, size, flush=True)
