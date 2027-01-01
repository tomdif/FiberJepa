"""DROID training shards can have very few, very long recordings.
Validate exact group membership against the archive instead of using a
lower bound on archive length. Use the same video decoder and exclusions.
"""

import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import omni_v12_droid_path_cache as cache
from .omni_v12_droid_grasp_cache import EXTRA
from .omni_v12_droid_path_cache import (
    BASE,
    CACHE,
    CLIPS,
    OUT,
    decode,
    digest,
    groups,
    identity,
    load,
    save,
)


def collect(nr, allowed, held, sha):
    f = CACHE / f"shard-{nr:05}.tar"
    while not f.exists():
        time.sleep(6)
    assert digest(f) == sha
    out = OUT / f"cache_{nr:02}.json"
    if out.exists():
        meta = load(out)
        assert meta["sha"] == sha and meta["exclusions"] == digest(CLIPS)
        return meta["episodes"]
    for k in ["dev", "train", "reserve"]:
        (CACHE / "cache" / f"{nr:02}" / k).mkdir(exist_ok=True, parents=True)
    with tarfile.open(f) as tar:
        listed = [m.name.rsplit("/", 1)[0] for m in tar if m.name.endswith("/trajectory.npz")]
    assert len(set(listed)) == len(listed)
    wanted = {identity(k) for k in listed if k in allowed}
    assert wanted.isdisjoint(held)
    rows = []
    with tarfile.open(f, "r|") as tar, ProcessPoolExecutor(6) as pool:
        queue = []
        for key, group in groups(tar):
            if key not in allowed:
                continue
            assert identity(key) in wanted and identity(key) not in held
            queue.append(pool.submit(decode, (key, group, nr)))
            if len(queue) == 18:
                rows.append(queue.pop(0).result())
        rows.extend(j.result() for j in queue)
    assert len(rows) == len(wanted) and {r["id"] for r in rows} == wanted
    count = sum(len(r["views"]) for r in rows)
    assert count > 0
    save(
        out,
        dict(
            episodes=rows,
            sha=sha,
            source=digest(Path(__file__)),
            decoder=digest(Path(cache.__file__)),
            listed=digest(BASE / "droid_paths_minus16_256p.csv"),
            exclusions=digest(CLIPS),
        ),
    )
    print("ready", nr, len(rows), count)


if __name__ == "__main__":
    allowed = {s.split()[0] for s in (BASE / "droid_paths_minus16_256p.csv").read_text().splitlines() if s}
    held = {identity(r["episode_path"]) for r in load(CLIPS)}
    assert len(held) == 16 and held.isdisjoint(set(map(identity, allowed)))
    sha = {s.split()[1]: s.split()[0] for s in (BASE / "SHA256SUMS").read_text().splitlines() if s}
    for nr in EXTRA[6:]:
        collect(nr, allowed, held, sha[f"droid_256p/shard-{nr:05}.tar"])
