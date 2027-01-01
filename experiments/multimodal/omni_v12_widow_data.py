"""Build a new external test set using the existing BridgeData V2 session split.

Read native actions and exact video timestamps. No state, instruction,
task label or success is used in the prediction inputs. All episodes and
sessions are selected before any model calls. Keep missing images explicit.
"""

import json
import time
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .omni_v12_cache import file_digest, save_json

ROOT = Path("sources/bridge")
INDEX = Path("benchmarks/multimodal/bridge_sources.json")
REGISTRY = INDEX.with_name("bridge.json")
OUT = Path("results/multimodal/omni_v12/comparison/widow_data")
DEST = Path("scratch/v12_widow")
SEED = 54182743
VIEWS = ["primary", "wrist"]


def read(p):
    return json.loads(p.read_text())


def checked(key, table):
    path = ROOT / key
    size, digest = table[key]
    assert path.stat().st_size == size and file_digest(path) == digest
    return path


def video(key, target, table):
    path = checked(key, table)
    found = {}
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        assert stream.average_rate == 5 and stream.start_time == 0
        stream.thread_count = 2
        ticks = 1 / (5 * stream.time_base)
        assert int(ticks) == ticks
        ticks = int(ticks)
        for start in sorted(target):
            src.seek(start * ticks, stream=stream, backward=True, any_frame=False)
            keep = set(range(start, start + 41, 4))
            for frame in src.decode(stream):
                assert frame.pts % ticks == 0
                k = frame.pts // ticks
                if k in keep:
                    img = frame.to_ndarray(format="rgb24")
                    found[k] = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
                    keep.remove(k)
                if k >= start + 40:
                    break
            assert not keep
    return found


def run():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    DEST.mkdir(exist_ok=True, parents=True)
    prior = read(REGISTRY)
    catalog = read(INDEX)
    assert (
        prior["files"]
        == file_digest(INDEX)
        == "472ae5f00db6cec31b227a90b04ade774e959dacbed8927fe1234836c728b7a2"
    )
    assert catalog["revision"] == "e52a7cfa7d9acdc6cf7a4ef630c403f78ed743e2"
    table = catalog["files"]
    small = read(checked("meta/info.json", table))
    assert small["fps"] == 5 and small["features"]["action"]["shape"] == [7]
    splits = {}
    for split in ["train", "dev", "test"]:
        path = Path("scratch/bridge") / split / "clips.npz"
        assert file_digest(path) == prior[split]["files"]["clips.npz"]
        with np.load(path, allow_pickle=False) as a:
            splits[split] = set(a["session"].tolist())
            if split == "test":
                test = a["episode"]
                sessions = a["session"]
                rgb = a["rgb_valid"].all(1)
                wrist = a["wrist_valid"].all(1)
    assert splits["test"].isdisjoint(splits["dev"] | splits["train"])

    def archive(prefix, cols):
        keys = sorted(k for k in table if k.startswith(prefix) and k.endswith(".parquet"))
        assert keys
        return pa.concat_tables([pq.read_table(checked(k, table), columns=cols) for k in keys])

    cols = ["episode_index", "length", "dataset_from_index", "dataset_to_index"]
    for name in VIEWS:
        cols.extend(
            [
                f"videos/observation.images.{name}/{k}"
                for k in ("file_index", "chunk_index", "from_timestamp", "to_timestamp")
            ]
        )
    meta = archive("meta/episodes/", cols)
    length = np.array(meta["length"])
    start = np.array(meta["dataset_from_index"])
    assert len(length) == 50418 and np.array_equal(np.array(meta["episode_index"]), np.arange(len(length)))
    np.testing.assert_array_equal(start + length, np.array(meta["dataset_to_index"]))
    np.testing.assert_array_equal(start + length, length.cumsum())
    logs = archive("data/", ["episode_index", "frame_index", "action", "index"])
    assert len(logs) == sum(length) and np.array_equal(np.asarray(logs["index"]), np.arange(len(logs)))
    rows = np.asarray(logs["episode_index"])
    ticks = np.asarray(logs["frame_index"])
    ok = rgb & (length[test] >= 41)
    paired = np.flatnonzero(ok & wrist)
    rest = np.flatnonzero(ok & ~wrist)
    assert len(paired) == 101 and len(rest) == 386
    rng = np.random.default_rng(SEED)
    selected = np.r_[paired, np.sort(rng.choice(rest, 96, replace=False))]
    ids = test[selected]
    off = np.array([rng.integers(length[i] - 40) for i in ids])
    actions = []
    for i, k in zip(ids, off, strict=True):
        j = int(start[i] + k)
        assert (rows[j : j + 41] == i).all() and np.array_equal(ticks[j : j + 41], np.arange(k, k + 41))
        actions.append(np.array(logs["action"].slice(j, 40).to_pylist(), np.float32).reshape(10, 4, 7))
    actions = np.stack(actions)
    assert actions.shape == (197, 10, 4, 7) and np.isfinite(actions).all()
    sources = {}
    demand = {}
    for name in VIEWS:
        prefix = f"videos/observation.images.{name}"
        assert np.max(np.array(meta[prefix + "/chunk_index"])) == 0
        a, b = [np.array(meta[prefix + "/" + s]) * 5 for s in ("from_timestamp", "to_timestamp")]
        np.testing.assert_allclose(a, np.rint(a), atol=0.000001, rtol=0)
        np.testing.assert_allclose(b - a, length, atol=0.000001, rtol=0)
        idx = ids if name == "primary" else ids[: len(paired)]
        files = np.array(meta[prefix + "/file_index"])[idx]
        starts = np.rint(a[idx]).astype(int) + off[: len(idx)]
        sources[name] = dict(files=files.tolist(), starts=starts.tolist())
        for j in sorted(set(files)):
            key = f"{prefix}/chunk-000/file-{j:03d}.mp4"
            demand[key] = table[key]
    plan = OUT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        index=file_digest(INDEX),
        registry=file_digest(REGISTRY),
        revision=catalog["revision"],
        seed=SEED,
        av=av.__version__,
        fps=5,
        paired=len(paired),
        pool=[test[paired].tolist(), test[rest].tolist()],
        ids=ids.tolist(),
        offsets=off.tolist(),
        lengths=length[ids].tolist(),
        sessions=sessions[selected].tolist(),
        selection=sources,
        videos=demand,
        criterion="Use all 101 test episodes with both views consistently available in the older eight-frame registry and at least 41 native observations. Separately draw 96 other primary-only episodes. Exact 5 Hz timestamps. Read unmodified 7-axis commands. Exclude no episode based on model scores. Log blank queried frames for sensitivity analysis. No training.",
    )
    if plan.exists():
        assert read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    print("sealed", lock, len(ids), len(demand), flush=True)
    for name in VIEWS:
        dest = DEST / (name + ".npz")
        receipt = OUT / (name + ".json")
        if receipt.exists():
            assert read(receipt)["plan"] == lock and read(receipt)["sha"] == file_digest(dest)
            continue
        assert not dest.exists()
        tick = time.monotonic()
        files = np.array(sources[name]["files"])
        starts = np.array(sources[name]["starts"])
        x = np.empty((len(files), 11, 224, 224, 3), np.uint8)
        for pos, j in enumerate(np.unique(files)):
            key = f"videos/observation.images.{name}/chunk-000/file-{j:03d}.mp4"
            which = np.flatnonzero(files == j)
            all_frames = video(key, starts[which], table)
            for i in which:
                x[i] = np.stack([all_frames[k] for k in range(starts[i], starts[i] + 41, 4)])
            if pos % 10 == 0:
                print(name, pos, len(set(files)), round(time.monotonic() - tick, 1), flush=True)
        blank = x.max(axis=(-1, -2, -3)) < 5
        tmp = dest.with_suffix(".part.npz")
        n = len(x)
        np.savez(tmp, rgb=x, commands=actions[:n], episode=ids[:n])
        tmp.rename(dest)
        save_json(
            receipt,
            dict(
                plan=lock,
                name=name,
                sha=file_digest(dest),
                blank=blank.tolist(),
                n=n,
                seconds=time.monotonic() - tick,
                outside=int((abs(actions[:n]) > 1.0).sum()),
            ),
        )
        print(name, n, int(blank.sum()), flush=True)


if __name__ == "__main__":
    run()
