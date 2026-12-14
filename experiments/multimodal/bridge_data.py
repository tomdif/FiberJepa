"""Prepare camera histories, measurements and descriptions from BridgeData V2.

One row is one whole demonstration. Group splits by recording session. Keep
the sensor clocks and missing images explicit. Only native observations are
used. No control sequence, date, class or demonstration ID reaches the model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import audit, droid_words, spoken_data
from . import bridge_download as dl
from .download import digest
from .robot_data import ensure, store

ROOT = Path("scratch/bridge")
CACHE = Path("scratch/bridge_frames")
INDEX = audit.PAPER / "bridge.json"
PARTS = ("train", "dev", "test")
VIEWS = {"primary": "rgb", "wrist": "wrist"}
TICKS = 8
MINIMUM = 11
HISTORY = 48
FPS = 5


def partition(date):
    ensure(isinstance(date, str) and len(date) == 19, "Recording group")
    tag = hashlib.sha256(("bridge1/" + date).encode()).digest()
    bucket = int.from_bytes(tag[:8], "big") % 1000
    return "dev" if bucket < 35 else "test" if bucket < 70 else "train"


def select(length):
    ensure(length >= MINIMUM, "Clip too short")
    # Rounded linspace with exact integer arithmetic.
    return (np.arange(TICKS) * (length - 1) + (TICKS - 1) // 2) // (TICKS - 1)


def timeline(table, view, lengths):
    """Map frame offsets to the exact files declared by the conversion."""
    prefix = "videos/observation.images." + view + "/"

    def col(k):
        return table[prefix + k].to_numpy()

    ensure((col("chunk_index") == 0).all(), "Unexpected video chunk")
    files = col("file_index")
    ticks = []
    for k in ("from_timestamp", "to_timestamp"):
        x = col(k) * FPS
        ensure(np.max(abs(x - np.rint(x))) < 1e-6, "Fractional video frame")
        ticks.append(np.rint(x).astype(np.int64))
    first, end = ticks
    ensure(
        np.array_equal(end - first, lengths)
        and np.all(np.diff(files) >= 0)
        and first[0] == 0
        and np.array_equal(first[1:], np.where(np.diff(files) == 0, end[:-1], 0)),
        "Video alignment",
    )
    return files, first, end


def read(root):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    dl.acquire(root, ["meta"], 2, True)
    info = audit.record(root / "meta/info.json")
    ensure(
        (info["total_episodes"], info["total_frames"], info["fps"]) == (50418, 1801162, FPS),
        "Unexpected release",
    )

    def load(paths, cols):
        return pa.concat_tables([pq.read_table(p, columns=cols) for p in sorted(paths)])

    names = ["episode_index", "length", "tasks", "dataset_from_index", "dataset_to_index"]
    names.extend(
        "videos/observation.images." + k + "/" + item
        for k in VIEWS
        for item in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    )
    meta = load(root.glob("meta/episodes/*/*.parquet"), names)
    logs = load(
        root.glob("data/*/*.parquet"),
        [
            "index",
            "frame_index",
            "episode_index",
            "timestamp",
            "observation.state",
            "language_instruction",
            "date",
            "task_index",
        ],
    )
    tasks = pq.read_table(root / "meta/tasks.parquet")
    lengths = meta["length"].to_numpy()
    end = np.cumsum(lengths)
    start = end - lengths
    count = len(lengths)
    ensure(
        count == info["total_episodes"]
        and (lengths > 0).all()
        and np.array_equal(meta["episode_index"].to_numpy(), np.arange(count))
        and np.array_equal(meta["dataset_from_index"].to_numpy(), start)
        and np.array_equal(meta["dataset_to_index"].to_numpy(), end)
        and end[-1] == len(logs) == info["total_frames"],
        "Episode ranges",
    )
    images = {k: timeline(meta, k, lengths) for k in VIEWS}
    ids = logs["episode_index"].to_numpy()
    pos = np.arange(len(logs))
    tick = pos - start[ids]
    ensure(
        np.array_equal(logs["index"].to_numpy(), pos)
        and np.array_equal(np.repeat(np.arange(count), lengths), ids)
        and np.array_equal(logs["frame_index"].to_numpy(), tick)
        and np.abs(logs["timestamp"].to_numpy() * FPS - tick).max() < 1e-4,
        "Measurement alignment",
    )
    for key in ("task_index", "language_instruction", "date"):
        values = logs[key].combine_chunks()
        codes = pc.dictionary_encode(values).indices.to_numpy()
        ensure(
            values.null_count == 0 and np.array_equal(codes, np.repeat(codes[start], lengths)),
            "Inconsistent within-episode " + key,
        )
    dates = logs["date"].take(start).to_pylist()
    texts = logs["language_instruction"].take(start).to_pylist()
    values = dict(
        zip(tasks["task_index"].to_pylist(), tasks["__index_level_0__"].to_pylist(), strict=True)
    )
    ensure(
        all(
            words == [t] and values[i] == t
            for t, words, i in zip(
                texts,
                meta["tasks"].to_pylist(),
                logs["task_index"].take(start).to_pylist(),
                strict=True,
            )
        ),
        "Instruction join",
    )
    state = np.stack(logs["observation.state"].to_numpy()).astype(np.float32)
    ensure(state.shape == (len(logs), 7) and np.isfinite(state).all(), "State shape")
    text = [droid_words.normalize(s) for s in texts]
    session = {v: i for i, v in enumerate(sorted(set(dates)))}
    split = np.asarray([partition(v) for v in dates])
    groups = np.array([session[v] for v in dates], np.int32)
    ok = np.asarray([bool(t) for t in text])
    eligible = np.flatnonzero(ok & (lengths >= MINIMUM))
    selected = np.stack([select(int(lengths[i])) for i in eligible])
    summary = dict(
        episodes=count,
        frames=len(logs),
        sessions=len(session),
        no_text=int((~ok).sum()),
        labeled_short=int((ok & (lengths < MINIMUM)).sum()),
        retained=len(eligible),
        sentences=len(set(text) - {""}),
    )
    print("Source", summary, flush=True)
    kept = set(eligible[split[eligible] == "train"])
    samples = state[np.repeat(np.isin(np.arange(count), list(kept)), lengths)]
    stats = dict(
        mean=samples.mean(0, dtype=np.float64).tolist(),
        std=samples.std(0, dtype=np.float64).clip(min=1e-5).tolist(),
    )
    return (
        summary,
        stats,
        images,
        eligible,
        selected,
        split[eligible],
        groups[eligible],
        lengths[eligible],
        [text[i] for i in eligible],
        end[eligible],
        state,
    )


def decode(job):
    """Check every decoded timestamp, retaining only declared frame indices."""
    import av
    import cv2

    cv2.setNumThreads(1)
    file, sha, n, indices, cached = job
    ensure(digest(file) == sha, "Video checksum mismatch")
    ensure(
        (np.diff(indices) > 0).all() and (indices >= 0).all() and (indices < n).all(),
        "Frame selection",
    )
    h = hashlib.sha256(sha.encode() + indices.astype("<i8").tobytes()).hexdigest()
    path = cached / (h + ".npy")
    record = cached / (h + ".json")
    if path.exists() and record.exists():
        check = audit.record(record)
        ensure(check == dict(frames=int(n), source=sha, sha=digest(path)), "Changed cached shard")
        return path
    result = np.empty((len(indices), 64, 64, 3), dtype=np.uint8)
    j = 0
    frames = 0
    with av.open(str(file)) as source:
        ensure(len(source.streams.video) == 1, "Multiple tracks")
        stream = source.streams.video[0]
        stream.thread_count = 1
        ensure(stream.frames == n and stream.average_rate == FPS, "Video count or rate")
        for frame in source.decode(stream):
            ensure(
                frame.width == 640
                and frame.height == 480
                and frame.pts is not None
                and frame.pts * FPS * frame.time_base.numerator
                == frames * frame.time_base.denominator,
                "Dropped or out-of-order frame",
            )
            if j < len(indices) and frames == indices[j]:
                result[j] = cv2.resize(
                    frame.to_ndarray(format="rgb24"), (64, 64), interpolation=cv2.INTER_AREA
                )
                j += 1
            frames += 1
    ensure(frames == n and j == len(indices), "Incomplete decode")
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.save(f, result, allow_pickle=False)
    os.replace(tmp, path)
    record.write_text(json.dumps(dict(frames=int(n), source=sha, sha=digest(path))) + "\n")
    return path


def jobs(root, cache, images, eligible, selected, split):
    files = audit.record(dl.INDEX)["files"]
    for view, (ix, begin, end) in images.items():
        for i in np.unique(ix):
            key = f"videos/observation.images.{view}/chunk-000/file-{i:03d}.mp4"
            keep = np.flatnonzero(ix[eligible] == i)
            indices = (begin[eligible[keep], None] + selected[keep]).ravel()
            inputs = (root / key, files[key][1], int(end[ix == i][-1]), indices, cache)
            yield view, keep, inputs


def convert(a, images, eligible, selected, split):
    a.cache.mkdir(exist_ok=True, parents=True)
    destinations = {}
    masks = {}
    row = np.zeros(len(eligible), int)
    for part in PARTS:
        target = a.root / part
        target.mkdir(exist_ok=True, parents=True)
        count = int((split == part).sum())
        row[split == part] = np.arange(count)
        for view, field in VIEWS.items():
            key = (part, view)
            path = target / (field + ".npy")
            ensure(not path.exists(), "Use a clean destination")
            destinations[key] = np.lib.format.open_memmap(
                path.with_suffix(".partial"),
                mode="w+",
                dtype=np.uint8,
                shape=(count, TICKS, 64, 64, 3),
            )
            masks[key] = np.full((count, TICKS), -1, np.int8)
    work = list(jobs(a.source, a.cache, images, eligible, selected, split))
    work.sort(key=lambda x: -x[-1][2])
    ensure(1 <= a.workers <= 16, "Worker count")
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(decode, job): (view, keep) for view, keep, job in work}
        for j, item in enumerate(as_completed(futures), 1):
            view, keep = futures[item]
            path = item.result()
            chunk = np.load(path, mmap_mode="r", allow_pickle=False).reshape(
                len(keep), TICKS, 64, 64, 3
            )
            valid = np.ptp(chunk, axis=(2, 3, 4)) > 2
            for part in PARTS:
                local = split[keep] == part
                where = row[keep[local]]
                ensure(np.all(masks[part, view][where] == -1), "Repeated frame")
                destinations[part, view][where] = chunk[local]
                masks[part, view][where] = valid[local]
            if j % 8 == 0 or j == len(work):
                print("Decoded", j, len(work), flush=True)
    for (part, view), x in destinations.items():
        ensure(np.all(masks[part, view] >= 0), "Unassigned observation")
        x.flush()
        output = a.root / part / (VIEWS[view] + ".npy")
        os.replace(output.with_suffix(".partial"), output)
    return {k: v.astype(bool) for k, v in masks.items()}


def run(a):
    import av
    import cv2
    import pyarrow

    raw, stats, images, eligible, selected, split, session, lengths, text, end, values = read(
        a.source
    )
    if a.check_only:
        return
    masks = convert(a, images, eligible, selected, split)
    summary = dict(
        files=digest(dl.INDEX),
        source=raw,
        normalization=stats,
        converter=digest(Path(__file__)),
        av=av.__version__,
        opencv=cv2.__version__,
        arrow=pyarrow.__version__,
        ticks=TICKS,
        minimum=MINIMUM,
        fps=FPS,
        history=HISTORY,
    )
    seen = {t for i, t in enumerate(text) if split[i] == "train"}
    for part in PARTS:
        chosen = np.flatnonzero(split == part)
        folder = a.root / part
        labels = [text[i] for i in chosen]
        unique = sorted(set(labels))
        ids = {s: i for i, s in enumerate(unique)}
        observations = end[chosen, None] + np.arange(-HISTORY, 0)
        present = observations >= (end[chosen] - lengths[chosen])[:, None]
        x = values[np.where(present, observations, 0)]
        x[~present] = 0
        img = masks[part, "primary"]
        arm = masks[part, "wrist"]
        ticks = (selected[chosen] - (lengths[chosen] - 1)[:, None]).astype(np.int32)
        data = dict(
            episode=eligible[chosen],
            session=session[chosen],
            state=x,
            measured=present,
            times=ticks,
            rgb_valid=img,
            wrist_valid=arm,
            text=spoken_data.encode(unique),
            label=np.array([ids[s] for s in labels], np.int64),
            familiar=np.array([s in seen for s in labels], bool),
        )
        store(folder / "clips.npz", **data)
        summary[part] = dict(
            videos=len(chosen),
            sentences=len(unique),
            sessions=len(set(session[chosen])),
            new_text=int((~data["familiar"]).sum()),
            blank_rgb=int((~img).sum()),
            blank_wrist=int((~arm).sum()),
            no_wrist=int((~arm.any(1)).sum()),
            no_rgb=int((~img.any(1)).sum()),
            keys=hashlib.sha256(
                b"".join(
                    data[k].tobytes()
                    for k in (
                        "episode",
                        "session",
                        "label",
                        "familiar",
                        "times",
                        "rgb_valid",
                        "wrist_valid",
                    )
                )
            ).hexdigest(),
            files={name: digest(folder / name) for name in ("clips.npz", "rgb.npy", "wrist.npy")},
        )
        print(part, summary[part], flush=True)
    if a.record:
        with INDEX.open("x") as f:
            f.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    ensure(audit.record(INDEX) == summary, "Different data conversion")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=dl.ROOT)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--record", action="store_true")
    run(p.parse_args())
