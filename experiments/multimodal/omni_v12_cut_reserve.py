"""Reserve recordings with three synchronized views not in any prior camera panel."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import omni_v12_camera_archive as hub
from .omni_v12_cache import file_digest, save_json

OUT = Path("results/multimodal/omni_v12/comparison/cut_reserve")
CAMS = ["exterior_1_left", "exterior_2_left", "wrist_left"]
SETS = [(191, 189, 115, 54), (221, 218, 133, 62)]
SEED = 48012939
TOTAL = 128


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
    original = OUT.parent.parent / "triview_cameras/plan.json"
    old = json.loads(original.read_text())
    assert old["reference"] == hub.REF and old["index"] == file_digest(index)
    excluded = sorted(set(old["excluded"]) | {i for group in old["cohorts"] for i in group["ids"]})
    assert len(excluded) == 576
    cohorts = []
    needs = []
    for a, c, b, d in SETS:
        take = (data["length"] >= 100) & (data["data/file_index"] == d) & (data["data/chunk_index"] == 0)
        for cam, part in zip(CAMS, (a, c, b), strict=True):
            take &= (data[f"videos/observation.images.{cam}/file_index"] == part) & (
                data[f"videos/observation.images.{cam}/chunk_index"] == 0
            )
        take &= ~np.isin(data["episode_index"], excluded)
        rng = np.random.default_rng(SEED + a)
        ix = np.sort(rng.choice(np.flatnonzero(take), TOTAL, replace=False))
        lengths = data["length"][ix]
        off = [int(rng.integers((n + 1) // 2 - 40)) for n in lengths]
        paths = [robot_file(d), video(CAMS[0], a), video(CAMS[1], c), video(CAMS[2], b)]
        needs.extend(paths)
        cohorts.append(
            dict(
                parts=[a, c, b, d],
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
        parent=file_digest(original),
        excluded=excluded,
        seed=SEED,
        n=TOTAL,
        cameras=CAMS,
        small=hub.catalog(hub.SMALL)[hub.WRIST],
        index=file_digest(index),
        cohorts=cohorts,
        files={p: catalog[p] for p in needs},
        criterion="Prior to examining outcomes draw 128 additional recordings in each of the same two file groups with the same camera layout. Exclude all 576 previous DROID episodes and filter eight-command fingerprints. Compare fixed Joint and Retain under the global maximum training threshold, without changing model weights or parameters on these episodes. Primary paired six-way recognition difference after a switch across every ordered camera pair. Report ordinary-view losses and changes by fit and camera. Reference gate uses median RGB jumps. These are new episodes within known files, which can share sites and operators.",
    )
    path = OUT / "plan.json"
    if path.exists():
        assert json.loads(path.read_text()) == spec
    else:
        save_json(path, spec)
    print("cohorts", [(v["parts"], v["eligible"]) for v in cohorts], flush=True)
    for key in [*needs[::4], *[k for k in needs if k.startswith("videos/")]]:
        output = hub.fetch(hub.FULL, key)
        print("verified", key, output.stat().st_size, flush=True)


if __name__ == "__main__":
    run()
