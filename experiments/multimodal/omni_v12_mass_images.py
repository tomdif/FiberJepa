"""Read intermediate RGB from development episodes, no command access."""

import json
from pathlib import Path

import numpy as np

from fiber import data

from .omni_v12_cache import file_digest, save_json
from .omni_v12_novel import REGISTRY

BASE = Path("results/multimodal/omni_v12")
OUT = Path("scratch/v12_mass_images")
TIMES = [0, 8, 16, 24, 25]


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    for t, h in REGISTRY.items():
        src = BASE / "fresh" / (t + ".json")
        assert file_digest(src) == h
        spec = json.loads(src.read_text())
        assert file_digest(Path(data.__file__)) == spec["archive"]
        rows = np.asarray(spec["row"][:64])[:, None] + np.array(TIMES)[None, :]
        ep = np.asarray(spec["episode"][:64])
        key = Path("scratch/v12_unseen") / (t + ".npz")
        assert file_digest(key) == spec["sha"]
        with data.Archive(t, root="/root/jepa-lab/data") as db:
            assert (db.episodes.ep[rows] == ep[:, None]).all()
            frames = db.frames(rows.ravel()).reshape((64, len(TIMES), 224, 224, 3))
        with np.load(key, allow_pickle=False) as z:
            orig = z["rgb"]
            assert np.array_equal(frames[:, 0], orig[:64]) and np.array_equal(frames[:, -1], orig[192:256])
        target = OUT / (t + ".npz")
        if not target.exists():
            tmp = target.with_suffix(".part.npz")
            np.savez_compressed(tmp, rgb=frames, rows=rows, episodes=ep)
            tmp.rename(target)
        with np.load(target, allow_pickle=False) as v:
            assert (
                np.array_equal(v["rgb"], frames)
                and np.array_equal(v["rows"], rows)
                and np.array_equal(v["episodes"], ep)
            )
        meta = dict(
            task=t,
            source=h,
            code=file_digest(Path(__file__)),
            times=TIMES,
            count=64,
            sha=file_digest(target),
            purpose="Only development episodes, 0 to 63. Train no model on this panel. Primary comparison predicts the spatial field of RGB change from command eight to sixteen with or without the starting frame, all sources and seeds. Secondary comparisons use zero to eight and sixteen to twenty-four. Check identity with the archived RGB pair. No success metric.",
        )
        dest = target.with_suffix(".json")
        if dest.exists():
            assert json.loads(dest.read_text()) == meta
        else:
            save_json(dest, meta)
        print(t, frames.shape, target.stat().st_size, flush=True)


if __name__ == "__main__":
    run()
