"""Reserve episodes outside earlier recording panels with no model queries."""

from pathlib import Path

import numpy as np

from . import omni_v12_outcomes as held
from .omni_v12_cache import file_digest, save_json

read = held.f.read
OUT = held.OUT.parent / "triview_reserve"
SEED = 82513119
LIMIT = 128


def draw(ids, counts, excluded):
    rng = np.random.default_rng(SEED)
    pool = np.flatnonzero((counts >= 41) & ~np.isin(ids, excluded))
    use = np.sort(rng.choice(pool, min(len(pool), LIMIT), replace=False))
    starts = [int(rng.integers(counts[x] - 40)) for x in use]
    return use, starts


def run():
    p = held.OUT / "plan.json"
    q = held.OUT.parent / "independent" / "plan.json"
    old = read(p)["registry"]
    following = read(q)["registry"]
    ids = {}
    for k in held.EXTRA:
        path = held.archive(k)
        assert old[k]["input"] == following[k]["input"] == file_digest(path)
        with np.load(path, allow_pickle=False) as f:
            ep = f["episode"]
            steps = f["step"]
            key, first, counts = np.unique(ep, return_index=True, return_counts=True)
            assert (np.diff(ep) != 0).sum() == len(key) - 1 and (np.diff(steps)[np.diff(ep) == 0] == 1).all()
            assert old[k]["lengths"] == counts.tolist()
            excluded = old[k]["ids"] + following[k]["ids"]
            assert len(set(excluded)) == 288
            use, starts = draw(key, counts, excluded)
            ids[k] = dict(
                input=old[k]["input"],
                positions=use.tolist(),
                ids=key[use].tolist(),
                starts=starts,
                rows=first[use].tolist(),
            )
            print(k, len(use), flush=True)
    assert ids["libero_rgb"] == ids["libero_wrist"]
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        reader=file_digest(Path(held.__file__)),
        parents=[file_digest(v) for v in (p, q)],
        seed=SEED,
        maximum=LIMIT,
        registry=ids,
        criterion="Reserve up to 128 remaining episodes of each source from the two recorded test archives after excluding the 288 in prior panels. Keep cameras together. Same comparison on both sources and the newly registered DROID triplets. No fitting. This exclusion concerns the earlier panels in this study only.",
    )
    if dest.exists():
        assert read(dest) == spec
    else:
        save_json(dest, spec)


if __name__ == "__main__":
    run()
