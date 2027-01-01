"""Freeze two paired camera cohorts using only timestamps and available frame counts."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import omni_v12_camera_archive as hub
from .omni_v12_cache import file_digest, save_json

OUT = Path("results/multimodal/omni_v12/holdout_cameras")
CAMS = ["exterior_1_left", "wrist_left"]
SETS = [(180, 108, 51), (210, 127, 59)]
SEED = 11598659
TOTAL = 96


def robot_file(d):
    return f"data/chunk-000/file-{d:03}.parquet"


def video(cam, v):
    return f"videos/observation.images.{cam}/chunk-000/file-{v:03}.mp4"


def valid_frames(meta, cam):
    start = meta[f"videos/observation.images.{cam}/from_timestamp"] * 15
    end = meta[f"videos/observation.images.{cam}/to_timestamp"] * 15
    assert np.max(np.abs(start - np.rint(start))) < 0.0001
    assert np.max(np.abs(end - np.rint(end))) < 0.0001
    assert (np.rint(end - start) == meta["length"]).all()
    return np.rint(start).astype(int)


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    index = hub.fetch(hub.FULL, hub.INDEX)
    keys = ["episode_index", "length", "data/chunk_index", "data/file_index"]
    for name in CAMS:
        keys.extend(
            [
                f"videos/observation.images.{name}/{field}"
                for field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
            ]
        )
    source = pq.read_table(index, columns=keys)
    data = {k: np.array(source[k]) for k in keys}
    times = [valid_frames(data, cam) for cam in CAMS]
    cohorts = []
    needs = []
    for a, b, d in SETS:
        take = (data["length"] >= 81) & (data["data/file_index"] == d) & (data["data/chunk_index"] == 0)
        for cam, part in zip(CAMS, (a, b), strict=True):
            take &= (data[f"videos/observation.images.{cam}/file_index"] == part) & (
                data[f"videos/observation.images.{cam}/chunk_index"] == 0
            )
        rng = np.random.default_rng(SEED + a)
        ix = np.sort(rng.choice(np.flatnonzero(take), TOTAL, replace=False))
        lengths = data["length"][ix]
        off = [int(rng.integers((n + 1) // 2 - 40)) for n in lengths]
        paths = [robot_file(d), video(CAMS[0], a), video(CAMS[1], b)]
        needs.extend(paths)
        cohorts.append(
            dict(
                parts=[a, b, d],
                eligible=int(take.sum()),
                positions=ix.tolist(),
                ids=data["episode_index"][ix].tolist(),
                lengths=lengths.tolist(),
                offsets=off,
                times=[v[ix].tolist() for v in times],
                files=paths,
            )
        )
    catalog = hub.catalog(hub.FULL)
    spec = dict(
        code=file_digest(Path(__file__)),
        reader=file_digest(Path(hub.__file__)),
        reference=hub.REF,
        seed=SEED,
        n=TOTAL,
        cameras=CAMS,
        small=hub.catalog(hub.SMALL)[hub.WRIST],
        index=file_digest(index),
        cohorts=cohorts,
        files={p: catalog[p] for p in needs},
        criterion="Choose two intersections with over 96 complete recordings by availability only. One window per selected episode and both simultaneous cameras. Exclude any nontrivial eight-command trajectory fingerprint overlapping the 100-recording study. The older wrist study keeps its own prior windows separately. No new training or selection by model success. The action block input is four pairs of commands averaged within pair.",
    )
    path = OUT / "plan.json"
    if path.exists():
        assert json.loads(path.read_text()) == spec
    else:
        save_json(path, spec)
    print("cohorts", [(v["parts"], v["eligible"]) for v in cohorts], flush=True)
    for key in [*needs[::3], *[k for k in needs if k.startswith("videos/")]]:
        output = hub.fetch(hub.FULL, key)
        print("verified", key, output.stat().st_size, flush=True)


if __name__ == "__main__":
    run()
