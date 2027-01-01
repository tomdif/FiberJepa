"""Pool the largest previously seen camera change over all training views.

There are no source-dependent thresholds. Each cell must leave its four-frame
color envelope by more than local variation and a common intensity floor.
The score uses the median cell. Test inputs never set the cutoff.
"""

from pathlib import Path

import numpy as np

from . import omni_v12_scope_cache as ref
from .omni_v12_cache import file_digest, save_json

DATA = Path("scratch/v12_shared_replay")
CACHE = Path("scratch/v12_surprise_scale")
OUT = ref.OUT.parent / "surprise_scale"
DIGEST = "7629965cf66eb9e1b847b8bf01267db823876416263af63fadd9c951fd455fb8"
read = ref.read
FLOOR = 8


def compress(x):
    assert x.shape[1:] == (11, 112, 112, 3) and x.dtype == np.uint8
    z = x.reshape(len(x), 11, 7, 16, 7, 16, 3).sum((3, 5), dtype=np.uint16)
    assert np.array_equal(z.sum((2, 3)), x.sum((2, 3)))
    return z


def score(previous, current):
    assert previous.shape == (len(current), 4, 7, 7, 3) and current.shape[1:] == (7, 7, 3)
    x = previous.astype(np.int32)
    t = current.astype(np.int32)
    lo = x.min(1)
    hi = x.max(1)
    outside = np.maximum(0, np.maximum(lo - t, t - hi)).sum(-1)
    span = (hi - lo).sum(-1)
    ratio = outside / (span + 3 * 256 * FLOOR)
    return np.partition(ratio.reshape(len(t), 49), 24, axis=1)[:, 24]


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    source = DATA / ref.OUT / "plan.json"
    p = read(source)
    assert file_digest(source) == DIGEST and file_digest(Path(ref.__file__)) == p["code"]
    desc = dict(
        code=file_digest(Path(__file__)),
        source=DIGEST,
        floor=FLOOR,
        files=list(p["registry"]),
        criterion="Calibrate one strict cutoff from all seven possible decisions in 14,658 training clips. At each cell the sum of absolute RGB departures beyond the four-frame range is divided by the sum of the three channel ranges plus eight intensity levels per channel. Trigger only if the median across cells beats the largest such training score. Freeze before evaluating. Recover with the Retain encoder. Test on previous ordinary and switched windows, then on untouched DROID triplets. Success means improved six-way action recognition after a switch and no losses without one. No fitting on test inputs. No hardware actions.",
    )
    plan = OUT / "plan.json"
    if plan.exists():
        assert read(plan) == desc
    else:
        save_json(plan, desc)
    n = 0
    threshold = 0
    for name, entry in p["registry"].items():
        raw = DATA / ref.CACHE / (name + ".npz")
        parent = DATA / ref.OUT / (name + ".json")
        r = read(parent)
        assert r["sha"] == file_digest(raw) and r["plan"] == DIGEST
        dst = OUT / (name + ".json")
        path = CACHE / (name + ".npz")
        if not dst.exists():
            with np.load(raw, allow_pickle=False) as a:
                assert a["episode"].tolist() == entry["ids"]
                z = compress(a["rgb"])
            levels = np.stack([score(z[:, i - 4 : i], z[:, i]) for i in range(4, 11)], 1)
            assert levels.shape == (r["n"], 7) and np.isfinite(levels).all()
            assert not path.exists()
            np.savez_compressed(path, sums=z, scores=levels)
            save_json(
                dst,
                dict(
                    plan=file_digest(plan),
                    source=file_digest(parent),
                    name=name,
                    n=len(z),
                    sha=file_digest(path),
                    maximum=float(levels.max()),
                ),
            )
        t = read(dst)
        assert t["plan"] == file_digest(plan) and file_digest(path) == t["sha"]
        n += t["n"]
        threshold = max(threshold, t["maximum"])
        print(name, t["n"], t["maximum"], flush=True)
    assert n == 14658
    result = dict(plan=file_digest(plan), threshold=threshold, n=n, count=n * 7)
    path = OUT / "threshold.json"
    if path.exists():
        assert read(path) == result
    else:
        save_json(path, result)
    print(result, flush=True)


if __name__ == "__main__":
    run()
