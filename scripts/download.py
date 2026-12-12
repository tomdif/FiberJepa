"""Stream the original LeWM archives into bounded local sparse HDF5 caches.

The pinned releases place all HDF5 chunk indices within the first 4 MiB.
Keep the training prefix, all selected eval pixels and bookkeeping columns.
A bitmask guards against reading a missing chunk as data. Never use the sparse
files outside this project's guarded reader. No credentials needed.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import requests
import zstandard as zs

DATA = Path("data")
M = 1 << 20
RELEASE = {
    "tworoom": (
        "tworooms",
        "tworoom.tar.zst",
        3425937909,
        "494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca",
        920809,
    ),
    "pusht": (
        "pusht",
        "pusht_expert_train.h5.zst",
        13136247974,
        "7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318",
        550000,
    ),
    "reacher": (
        "reacher",
        "reacher.tar.zst",
        23750614946,
        "4ff2385e49712caa89f21b8e0a246e2614b621d3f22cf2d1224d845e879a1cc2",
        110000,
    ),
    "cube": (
        "cube",
        "cube_single_expert.tar.zst",
        46184624478,
        "3725d6a01abd492164441ef0a27e588f52b94a118fab56b96987b1a34a6c2600",
        400000,
    ),
}
COLS = ["ep_idx", "episode_idx", "step_idx", "ep_len", "ep_offset", "action", "pixels"]
EXTRA = dict(
    tworoom=["proprio"],
    pusht=["state"],
    reacher=["qpos", "qvel"],
    cube=["qpos", "qvel", "privileged_block_0_pos", "privileged_block_0_quat"],
)


class HTTPChunks:
    def __init__(self, task, workers=2, size=96 * M):
        repo, file, self.length, self.expected, _ = RELEASE[task]
        self.url = f"https://huggingface.co/datasets/quentinll/lewm-{repo}/resolve/main/{file}"
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.size = size
        self.count = (self.length + size - 1) // size
        self.workers = workers
        self.futures = {i: self.pool.submit(self.chunk, i) for i in range(min(self.count, workers))}
        self.n = 0
        self.buf = memoryview(b"")
        self.sha = hashlib.sha256()
        self.t = time.monotonic()

    def chunk(self, i):
        start = i * self.size
        end = min(start + self.size, self.length) - 1
        for retry in range(15):
            try:
                r = requests.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                    timeout=(20, 90),
                )
                if (
                    r.status_code != 206
                    or len(r.content) != end - start + 1
                    or r.headers["Content-Range"] != f"bytes {start}-{end}/{self.length}"
                ):
                    raise IOError(f"Unexpected range {r.status_code} {len(r.content)}")
                return r.content
            except (requests.RequestException, IOError, KeyError) as e:
                print("retry", i, retry, type(e).__name__, flush=True)
                time.sleep(min(60, 2**retry))
        raise IOError(f"Range request failed at {start}")

    def read(self, n):
        if not self.buf:
            i = self.n
            if i == self.count:
                return b""
            self.buf = memoryview(self.futures.pop(i).result())
            self.sha.update(self.buf)
            if i + self.workers < self.count:
                self.futures[i + self.workers] = self.pool.submit(self.chunk, i + self.workers)
            self.n += 1
            if self.n % 8 == 1 or self.n == self.count:
                print(f"chunk {self.n}/{self.count}, {time.monotonic() - self.t:.1f}s", flush=True)
        b, self.buf = self.buf[:n], self.buf[n:]
        return b

    def close(self):
        self.pool.shutdown(cancel_futures=True)


def setup(task, n, limit):
    keep = np.zeros((n + 99) // 100, dtype=bool)
    keep[: (limit + 99) // 100] = True
    if limit >= n:
        return keep
    if task == "pusht":
        p = DATA / "pusht_state.npz"
        if not p.exists():
            raise FileNotFoundError(
                "Supply the existing PushT index from prep_data.py as data/pusht_state.npz"
            )
        q = np.load(p)
        ep, st, lens = q["ep"], q["st"], q["ep_len"]
    elif task in ("cube", "reacher"):
        assert n == 2010000
        ep, st = np.divmod(np.arange(n), 201)
        lens = np.full(10000, 201)
    else:
        raise ValueError(task)
    held = np.zeros(len(lens), bool)
    held[np.random.default_rng(123).choice(len(lens), len(lens) // 10, replace=False)] = True

    def add(r, d):
        for s in (0, d, -1):
            keep[np.maximum(r + s, 0) // 100] = True

    for d in (15, 25, 50, 75):
        valid = np.flatnonzero(st + d < lens[ep])
        if d in (25, 50, 75):
            for seed in (42, 0, 1):
                add(valid[np.random.default_rng(seed).choice(len(valid) - 1, 50, replace=False)], d)
        if d == 25:
            for seed in (42, 0, 1):
                add(
                    valid[np.random.default_rng(seed).choice(len(valid) - 1, 100, replace=False)], d
                )
            add(valid[np.random.default_rng(42).choice(len(valid) - 1, 500, replace=False)], d)
        if task == "pusht":
            valid = valid[(st[valid] >= 5) & held[ep[valid]]]
            add(np.random.default_rng(1000).choice(valid, 100, replace=False), d)
    return keep


def indexes(header, task, limit):
    length = int.from_bytes(header[28:36], "little")
    assert header[:8] == b"\x89HDF\r\n\x1a\n"
    parts = []
    with tempfile.TemporaryFile() as f:
        f.write(header)
        f.truncate(length)
        with h5py.File(f, "r") as h:
            n = len(h["pixels"])
            keep = setup(task, n, limit)
            for k in COLS + EXTRA[task]:
                if k not in h:
                    assert k in ("ep_idx", "episode_idx")
                    continue
                d = h[k]
                assert d.chunks[1:] == d.shape[1:]
                assert d.id.get_num_chunks() == (len(d) + d.chunks[0] - 1) // d.chunks[0]
                for i in range(d.id.get_num_chunks()):
                    c = d.id.get_chunk_info_by_coord((i * d.chunks[0],) + (0,) * (d.ndim - 1))
                    assert c.chunk_offset[0] == i * d.chunks[0]
                    if k == "pixels" and not keep[i]:
                        continue
                    assert c.byte_offset >= len(header) and c.size > 0
                    parts.append((c.byte_offset, c.byte_offset + c.size))
    return sorted(parts), keep, length


def stream(task, limit, workers):
    path = DATA / (task + ".sparse.h5")
    if path.exists():
        raise FileExistsError(path)
    source = HTTPChunks(task, workers)
    temp = path.with_suffix(".part")
    try:
        with (
            zs.ZstdDecompressor().stream_reader(
                source, read_size=M, read_across_frames=True, closefd=False
            ) as reader,
            open(temp, "wb") as out,
        ):
            if task != "pusht":
                assert reader.read(512).split(b"\x00")[0].endswith(b".h5")
            header = reader.read(4 * M)
            parts, keep, length = indexes(header, task, limit)
            need = sum(end - start for start, end in parts)
            print(task, len(parts), "chunks", "%.2f GB" % (need / 1e9), flush=True)
            if shutil.disk_usage(DATA).free < need + 16 * 1024 * M:
                raise OSError("Too little free space")
            out.write(header)
            out.truncate(length)
            idx = 0
            loc = len(header)
            while True:
                b = reader.read(8 * M)
                if not b:
                    break
                nxt = loc + len(b)
                while idx < len(parts):
                    start, end = parts[idx]
                    if start >= nxt:
                        break
                    out.seek(max(loc, start))
                    out.write(memoryview(b)[max(start - loc, 0) : min(end, nxt) - loc])
                    if end > nxt:
                        break
                    idx += 1
                loc = nxt
            if loc < length or idx != len(parts) or source.sha.hexdigest() != source.expected:
                raise IOError("Incomplete download or wrong digest")
        np.save(DATA / f"{task}.chunks.npy", keep)
        with h5py.File(temp, "r") as h:
            ep = h["episode_idx" if task == "pusht" else "ep_idx"][:]
            st = h["step_idx"][:]
            assert np.all(h["ep_offset"][:][ep] + st == np.arange(len(st)))
            for i in np.flatnonzero(keep)[:: max(1, keep.sum() // 30)]:
                assert h["pixels"][100 * i].max() > 0
            if task in ("cube", "reacher"):
                assert np.all(h["ep_len"][:] == 201)
            if task == "pusht":
                p = np.load(DATA / "pusht_state.npz")
                assert np.array_equal(ep, p["ep"]) and np.array_equal(st, p["st"])
                assert np.allclose(h["state"][:], p["state"])
        path.parent.mkdir(exist_ok=True)
        temp.rename(path)
        print(task, source.sha.hexdigest(), "verified", flush=True)
    finally:
        source.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=RELEASE, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--prefix", type=int)
    opt = p.parse_args()
    DATA.mkdir(exist_ok=True)
    for task in opt.task:
        stream(task, opt.prefix or RELEASE[task][-1], opt.workers)
