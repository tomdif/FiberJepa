"""Produce disjoint visual context and action-retrieval windows from v10-excluded episodes.
No future image is used in the context. No simulator state is exported.
"""

import json
from pathlib import Path

import numpy as np

from fiber.data import Archive

from .omni_v12_cache import file_digest, save_json


def run():
    root = Path("results/multimodal/omni_v12")
    dest = Path("scratch/v12_response_windows")
    dest.mkdir(exist_ok=True, parents=True)
    out = root / "response_windows"
    out.mkdir(exist_ok=True)
    split = Path("models/multimodal/fiber_v10_clear_excluded_s0.train_split.json")
    for t in ("pusht", "reacher", "tworoom", "cube"):
        source = root / "fresh" / f"{t}.json"
        ids = json.loads(source.read_text())["episode"][:64]
        train = json.loads(split.read_text())[t]["train_episodes"]
        assert set(ids).isdisjoint(train) and len(set(ids)) == 64
        target = dest / (t + ".npz")
        meta = out / (t + ".json")
        assert not meta.exists() and not target.exists()
        images = []
        blocks = []
        starts = []
        with Archive(t, root=Path("/root/jepa-lab/data")) as db:
            for i, e in enumerate(ids):
                n = int(db.episodes.lengths[e])
                start = int(np.random.default_rng(187104 + i).integers(n - 40))
                offset = int(db.episodes.offsets[e]) + start
                starts.append(start)
                images.append(db.frames(offset + np.arange(0, 41, 4)))
                actions = db._f["action"][offset : offset + 40]
                assert np.isfinite(actions).all()
                blocks.append(actions.astype(np.float32).reshape(10, 4, -1))
        imgs = np.stack(images)
        assert imgs.shape == (64, 11, 224, 224, 3) and imgs.dtype == np.uint8
        np.savez_compressed(
            target, rgb=imgs, commands=np.stack(blocks), episode=np.array(ids), offset=np.array(starts)
        )
        save_json(
            meta,
            dict(
                code=file_digest(Path(__file__)),
                registry=file_digest(source),
                split=file_digest(split),
                ids=ids,
                starts=starts,
                maximum=float(np.abs(np.stack(blocks)).max()),
                outside=int((np.abs(np.stack(blocks)) > 1.0).sum()),
                axes=blocks[0].shape[-1],
                sha=file_digest(target),
                seed=187104,
            ),
        )
        print(t, len(ids), target.stat().st_size, flush=True)


if __name__ == "__main__":
    run()
