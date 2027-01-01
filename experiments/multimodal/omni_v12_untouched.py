"""Lock remaining fresh episodes for a prospective actuator robustness test.
Use the same exclusion pools as the earlier holdout and no earlier starts.
Pairs come from three disjoint sessions in each environment. Every session
uses three ordinary calibration episodes plus six subsequent goals.
"""

from pathlib import Path

import numpy as np

from fiber import data

from . import omni_v12_fresh as registry
from .omni_v12_cache import file_digest, save_json

OUT = registry.FRESH.parent / "untouched"
DEST = Path("scratch/v12_untouched")
SEED = 31871091
N = 27


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    DEST.mkdir(exist_ok=True, parents=True)
    for idx, t in enumerate(registry.base.TASKS):
        path = registry.FRESH / f"{t}.json"
        old = registry.read(path)
        assert old["code"] == file_digest(Path(registry.__file__)) and old["archive"] == file_digest(
            Path(data.__file__)
        )
        with data.Archive(t, root="/root/jepa-lab/data") as db:
            ep = db.episodes
            previous, meta = registry.draw(t, ep, registry.N, registry.SEED + idx)
            assert (
                old["draw"] == meta
                and previous.tolist() == old["row"]
                and ep.ep[previous].tolist() == old["episode"]
            )
            assert old["split"] == file_digest(registry.pack.SPLIT)
            free = sorted(set(meta["allowed"]) - set(old["episode"]))
            assert len(free) >= N
            rng = np.random.default_rng(SEED + idx)
            episodes = rng.permutation(free)[:N]
            assert set(episodes).isdisjoint(registry.read(registry.pack.SPLIT)[t]["train_episodes"])
            rows = ep.offsets[episodes] + rng.integers(0, ep.lengths[episodes] - 25)
            assert np.array_equal(ep.ep[rows], episodes) and np.array_equal(ep.ep[rows + 25], episodes)
            both = np.r_[rows, rows + 25]
            order = both.argsort()
            assert len(set(both)) == 2 * N
            fields = {k: db._f[k][both[order]][np.argsort(order)] for k in registry.pack.FIELDS[t]}
            rgb = db.frames(both)
            assert rgb.shape == (2 * N, 224, 224, 3)
            bundle = DEST / f"{t}.npz"
            values = dict(
                row=rows, episode=episodes, start=ep.st[rows], rgb=rgb, axes=db.act.shape[-1], **fields
            )
            if not bundle.exists():
                tmp = bundle.with_suffix(".part.npz")
                np.savez_compressed(tmp, **values)
                tmp.rename(bundle)
            with np.load(bundle, allow_pickle=False) as z:
                assert set(z.files) == set(values) and all(np.array_equal(z[k], v) for k, v in values.items())
            record = dict(
                seed=SEED + idx,
                code=file_digest(Path(__file__)),
                parent=file_digest(path),
                archive=old["archive"],
                task=t,
                n=N,
                axes=db.act.shape[-1],
                sha=file_digest(bundle),
                offset=ep.offsets[episodes].tolist(),
                length=ep.lengths[episodes].tolist(),
                row=rows.tolist(),
                start=ep.st[rows].tolist(),
                episode=episodes.tolist(),
                eligible=len(free),
                criterion="Locked simulation starts. Three sessions of nine. History and test sets disjoint. No additional training or tuning on any records. Alternate standard and cross goals in the six tests per session. Report any loss at 25 or 50. Different maps on a session reuse initial states. Session and domain are the units of replication.",
            )
            meta = OUT / (t + ".json")
            if meta.exists():
                assert registry.read(meta) == record
            else:
                save_json(meta, record)
            print(t, len(free), len(rows), flush=True)


if __name__ == "__main__":
    run()
