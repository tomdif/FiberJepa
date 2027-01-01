"""Increase temporal coverage without changing the training episodes."""

import shutil
import time
from pathlib import Path

import numpy as np

from . import omni_v12_scope_cache as old
from .omni_v12_cache import file_digest, save_json

OUT = old.OUT.parent / "way_coverage"
CACHE = Path("scratch/v12_way_coverage")
SOURCE = "7629965cf66eb9e1b847b8bf01267db823876416263af63fadd9c951fd455fb8"
STRIDE = 32
CHUNK = 1024


def walk(r, lengths):
    picks = []
    for ep, row in zip(r["ids"], r["rows"], strict=True):
        last = int(lengths[row]) - 41
        assert last >= 0
        count = (last + STRIDE - 1) // STRIDE
        starts = np.linspace(0, last, count + 1, dtype=int)
        assert starts[0] == 0 and starts[-1] == last and np.diff(starts).max(initial=0) <= STRIDE
        picks.extend((ep, row, int(s)) for s in starts)
    return np.asarray(picks, np.int64)


def pack():
    source = old.OUT / "plan.json"
    cfg = old.read(source)
    assert file_digest(source) == SOURCE and cfg["code"] == file_digest(Path(old.__file__))
    CACHE.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    tic = time.monotonic()
    for t in old.ORIGINAL:
        r = old.register(t)
        assert r == cfg["registry"][t]
        meta = old.read(old.ROOT / t / "index.json")
        lengths = meta.get("lengths", [201] * len(meta["splits"]["train"]))
        visits = walk(r, lengths)
        plan = dict(
            task=t,
            code=file_digest(Path(__file__)),
            source=SOURCE,
            episodes=len(r["ids"]),
            n=len(visits),
            stride=STRIDE,
            chunk=CHUNK,
            parts=[],
        )
        for j in range(0, len(visits), CHUNK):
            key = f"{t}_{j:06}"
            data = CACHE / (key + ".npz")
            receipt = OUT / (key + ".json")
            if receipt.exists():
                assert old.read(receipt)["sha"] == file_digest(data)
            else:
                assert not data.exists() and shutil.disk_usage(CACHE).free > 6 * 2**30
                ep, idx, start = visits[j : j + CHUNK].T
                rgb, u = old.clips(
                    t, dict(input=r["input"], ids=ep.tolist(), rows=idx.tolist(), starts=start.tolist())
                )
                delta = rgb.copy()
                delta[:, 1:] -= rgb[:, :-1]
                # Modulo 256 differences are a lossless transport encoding.
                np.testing.assert_array_equal(np.cumsum(delta, axis=1, dtype=np.uint8), rgb)
                tmp = CACHE / (key + ".tmp.npz")
                np.savez_compressed(tmp, episode=ep, row=idx, start=start, delta=delta, u=u)
                tmp.rename(data)
                save_json(
                    receipt,
                    dict(
                        code=plan["code"],
                        source=SOURCE,
                        task=t,
                        j=j,
                        size=len(ep),
                        sha=file_digest(data),
                        bytes=data.stat().st_size,
                        seconds=time.monotonic() - tic,
                    ),
                )
            plan["parts"].append([key, file_digest(receipt)])
            print(key, len(visits), data.stat().st_size, round(time.monotonic() - tic, 2), flush=True)
        dst = OUT / f"{t}.json"
        if dst.exists():
            assert old.read(dst) == plan
        else:
            save_json(dst, plan)


if __name__ == "__main__":
    pack()
