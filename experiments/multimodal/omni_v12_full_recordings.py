"""Produce disjoint visual context and action-retrieval windows from v10-excluded episodes.
No future image is used in the context. No simulator state is exported.
"""

import subprocess
from pathlib import Path

import numpy as np

from .omni_v12_cache import file_digest, save_json


def robot():
    import cv2
    import pyarrow.parquet as pq

    cv2.setNumThreads(1)
    root = Path("scratch/droid100_real_robot")
    source = root / "data/chunk-000/file-000.parquet"
    output = Path("scratch/v12_full_windows")
    meta = Path("results/multimodal/omni_v12/full_windows")
    table = pq.read_table(source, columns=["episode_index", "frame_index", "action"])
    eps = np.asarray(table["episode_index"])
    frames = np.asarray(table["frame_index"])
    commands = np.array(table["action"].to_pylist(), dtype=np.float32)
    assert len(np.unique(eps)) == 100 and np.isfinite(commands).all()
    commands[:, 6] = commands[:, 6] * 2.0 - 1.0
    ids = []
    blocks = []
    starts = []
    skipped = []
    wanted = []
    for i in range(100):
        idx = np.flatnonzero(eps == i)
        assert (np.diff(idx) == 1).all() and np.array_equal(frames[idx], np.arange(len(idx)))
        L = (len(idx) + 1) // 2
        if L < 41:
            skipped.append(i)
            continue
        off = int(np.random.default_rng(497183 + i).integers(L - 40))
        rr = idx[2 * off]
        wanted.extend((rr + np.arange(0, 81, 8)).tolist())
        blocks.append(commands[rr : rr + 80].reshape(10, 4, 2, 7).mean(2))
        ids.append(i)
        starts.append(off)
    assert sorted(set(wanted)) == wanted
    for camera in (1, 2):
        name = f"droid{camera}"
        video = root / f"videos/observation.images.exterior_image_{camera}_left/chunk-000/file-000.mp4"
        target = output / (name + ".npz")
        spec = meta / (name + ".json")
        assert not target.exists() and not spec.exists()
        frames_out = []
        # Decode complete AV1 streams in software. Resize selected
        # RGB frames using the same area interpolation as other views.
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-threads",
                "2",
                "-c:v",
                "libdav1d",
                "-i",
                str(video),
                "-an",
                "-vsync",
                "0",
                "-threads",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
        )
        try:
            selected = set(wanted)
            for k in range(len(eps)):
                buf = proc.stdout.read(320 * 180 * 3)
                assert len(buf) == 320 * 180 * 3
                if k in selected:
                    im = np.frombuffer(buf, dtype=np.uint8).reshape(180, 320, 3)
                    frames_out.append(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA))
            assert proc.stdout.read(1) == b"" and proc.wait() == 0
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
        x = np.stack(frames_out).reshape(len(ids), 11, 224, 224, 3)
        np.savez_compressed(
            target, rgb=x, commands=np.stack(blocks), episode=np.array(ids), offset=np.array(starts)
        )
        save_json(
            spec,
            dict(
                code=file_digest(Path(__file__)),
                video=file_digest(video),
                source=file_digest(source),
                seed=497183,
                lengths=np.bincount(eps).tolist(),
                ids=ids,
                starts=starts,
                skipped=skipped,
                axes=7,
                maximum=float(np.abs(np.stack(blocks)).max()),
                outside=int((np.abs(np.stack(blocks)) > 1.0).sum()),
                sha=file_digest(target),
            ),
        )
        print(name, len(ids), target.stat().st_size, flush=True)


if __name__ == "__main__":
    robot()
