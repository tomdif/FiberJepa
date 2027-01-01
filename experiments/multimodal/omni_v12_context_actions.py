"""Package only five past commands, excluding the current row, from internal screening starts."""

import json
from pathlib import Path

import h5py
import numpy as np

from fiber import data

from .omni_v12_cache import file_digest, save_json

PREFIX = 5
SIZE = 64
ROOT = Path("results/multimodal/omni_v12/fresh")
OUT = Path("scratch/v12_context_actions")
TASKS = ["pusht", "reacher", "tworoom", "cube"]


def indices(rows, starts):
    rows = np.asarray(rows, dtype=np.int64)
    starts = np.asarray(starts, dtype=np.int64)
    assert rows.ndim == 1 and starts.shape == rows.shape and (starts >= 0).all() and (rows >= starts).all()
    shifts = np.arange(-PREFIX, 0)
    pos = np.where(starts[:, None] + shifts >= 0, rows[:, None] + shifts, -1)
    assert (pos < rows[:, None]).all()
    return pos


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    for t in TASKS:
        source = ROOT / (t + ".json")
        r = json.loads(source.read_text())
        assert r["archive"] == file_digest(Path(data.__file__)) and r["task"] == t
        rows = np.array(r["row"][:SIZE])
        ep = np.array(r["episode"][:SIZE])
        local = np.array(r["start"][:SIZE])
        pos = indices(rows, local)
        with h5py.File(Path("/root/jepa-lab/data") / data.FILE_NAMES[t], "r") as ds:
            offset = ds["ep_offset"][:]
            size = ds["ep_len"][:]
            assert np.array_equal(rows, offset[ep] + local) and (local < size[ep]).all()
            raw = ds["action"]
            d = raw.shape[1]
            history = np.zeros((SIZE, PREFIX, d), np.float32)
            for i, ids in enumerate(pos):
                ok = ids[ids >= 0]
                a = max(int(offset[ep[i]]), int(rows[i] - PREFIX))
                assert np.array_equal(ok, np.arange(a, rows[i]))
                if len(ok):
                    value = raw[a : int(rows[i])]
                    assert value.shape == (len(ok), d) and np.isfinite(value).all()
                    history[i, -len(ok) :] = value
            # Independent scalar reads on every valid entry verify offsets and order.
            for i, ids in enumerate(pos):
                for k, idx in enumerate(ids):
                    if idx >= 0:
                        assert offset[ep[i]] <= idx < rows[i]
                        assert np.array_equal(history[i, k], np.asarray(raw[idx], np.float32))
                    else:
                        assert not history[i, k].any()
        record = dict(
            source=file_digest(source),
            code=file_digest(Path(__file__)),
            archive=r["archive"],
            task=t,
            axes=d,
            history=history.tolist(),
            positions=pos.tolist(),
            slots=PREFIX,
            n=SIZE,
        )
        path = OUT / (t + ".json")
        if path.exists():
            assert json.loads(path.read_text()) == record
        else:
            save_json(path, record)
        print(t, file_digest(path), int((pos < 0).sum()), float(np.abs(history).max()), flush=True)


if __name__ == "__main__":
    run()
