"""Prepare frozen evaluation windows. No model scoring occurs on this machine."""

import hashlib
import json
import subprocess
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import pyarrow.parquet as pq

from . import omni_v12_triview_cameras as registry
from .omni_v12_cache import file_digest, save_json

hub = registry.hub
ROOT = Path("scratch/v12_triview_windows")
META = registry.OUT


def fingerprints(u):
    for i in range(len(u) - 7):
        v = u[i : i + 8, :6]
        if np.linalg.norm(v) > 0.25:
            yield hashlib.sha256(np.rint(v * 1.0e4).astype("<i4").tobytes()).digest()


def decode(video, starts):
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,nb_frames,avg_frame_rate",
            "-of",
            "json",
            str(video),
        ]
    )
    info = json.loads(probe)["streams"][0]
    assert (info["codec_name"], info["width"], info["height"], info["avg_frame_rate"]) == (
        "av1",
        320,
        180,
        "15/1",
    )
    assert min(starts) >= 0 and max(starts) + 80 < int(info["nb_frames"]) and all(np.diff(starts) > 80)
    rule = "select='" + "+".join(f"between(n,{k},{k + 80})*not(mod(n-{k},8))" for k in starts) + "'"
    # Count by decoded ordinal, keeping the original contiguous frame cadence.
    result = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "3",
            "-filter_threads",
            "1",
            "-c:v",
            "libdav1d",
            "-i",
            str(video),
            "-an",
            "-vf",
            rule,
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
    frames = []
    try:
        for i in range(11 * len(starts)):
            pixels = result.stdout.read(320 * 180 * 3)
            if len(pixels) != 320 * 180 * 3:
                raise ValueError(f"Truncated output at frame {i}")
            rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(180, 320, 3)
            frames.append(cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA))
        assert result.stdout.read(1) == b"" and result.wait() == 0
    finally:
        result.stdout.close()
        if result.poll() is None:
            result.terminate()
            result.wait()
    return np.stack(frames).reshape(len(starts), 11, 224, 224, 3), info


def store(name, video, starts, ids, offsets, actions, evidence):
    path = ROOT / (name + ".npz")
    dst = META / (name + ".json")
    if dst.exists():
        assert file_digest(path) == json.loads(dst.read_text())["sha"]
        return
    assert not path.exists() and len(starts) == len(ids) == len(offsets) == len(actions)
    tic = time.monotonic()
    x, info = decode(video, starts)
    cmd = np.stack(actions)
    assert cmd.shape == (len(starts), 10, 4, 7) and np.isfinite(cmd).all()
    np.savez_compressed(path, rgb=x, commands=cmd, episode=np.array(ids), offset=np.array(offsets))
    save_json(
        dst,
        dict(
            name=name,
            code=file_digest(Path(__file__)),
            plan=file_digest(META / "plan.json"),
            video=file_digest(video),
            info=info,
            starts=starts,
            ids=ids,
            offsets=offsets,
            sha=file_digest(path),
            evidence=evidence,
            maximum=float(abs(cmd).max()),
            outside=int((abs(cmd) > 1.0).sum()),
            seconds=time.monotonic() - tic,
        ),
    )
    print(name, len(ids), path.stat().st_size, round(time.monotonic() - tic, 1), flush=True)


def blocks(u, off):
    return u[2 * off : 2 * off + 80].reshape(10, 4, 2, 7).mean(2)


def run():
    cv2.setNumThreads(1)
    ROOT.mkdir(exist_ok=True, parents=True)
    plan = json.loads((META / "plan.json").read_text())
    assert plan["code"] == file_digest(Path(registry.__file__)) and plan["reference"] == hub.REF
    # Action-only comparisons against all previous real data, prior to image extraction.
    source = Path("scratch/droid100_real_robot/data/chunk-000/file-000.parquet")
    ref = META.parent / "full_windows/droid1.json"
    prior = json.loads(ref.read_text())
    assert (
        prior["source"]
        == file_digest(source)
        == hub.catalog(hub.SMALL)["data/chunk-000/file-000.parquet"]["sha"]
    )
    data = pq.read_table(source, columns=["episode_index", "frame_index", "action"])
    e = np.asarray(data["episode_index"])
    frame = np.asarray(data["frame_index"])
    u = np.array(data["action"].to_pylist(), np.float32)
    u[:, 6] = 2.0 * u[:, 6] - 1.0
    assert np.bincount(e).tolist() == prior["lengths"]
    keys = set()
    refs = []
    for i in np.unique(e):
        keys.update(fingerprints(u[e == i]))
    for path in sorted(Path("/root/jepa-lab/data/hjepa/droid/droid_raw").rglob("trajectory.h5")):
        with h5py.File(path, "r") as raw:
            keys.update(fingerprints(raw["action/cartesian_velocity"][:]))
        refs.append(file_digest(path))
    assert len(refs) == 16
    older = json.loads((META.parent / "holdout_cameras/plan.json").read_text())
    old = json.loads((META.parent / "reserve_cameras/plan.json").read_text())
    assert plan["parent"] == file_digest(META.parent / "reserve_cameras/plan.json") and old[
        "parent"
    ] == file_digest(META.parent / "holdout_cameras/plan.json")
    assert set(plan["excluded"]) == {
        i for prior_run in [older, old] for c in prior_run["cohorts"] for i in c["ids"]
    }
    old["cohorts"].extend(older["cohorts"])
    for c in old["cohorts"]:
        src = hub.fetch(hub.FULL, c["files"][0])
        data = pq.read_table(src, columns=["episode_index", "action.cartesian_velocity"])
        e = np.asarray(data["episode_index"])
        v = np.asarray(data["action.cartesian_velocity"].to_pylist(), np.float32)
        for i in c["ids"]:
            ix = np.flatnonzero(e == i)
            assert len(ix) >= 81
            keys.update(fingerprints(v[ix]))
    previous = set(keys)
    for index, c in enumerate(plan["cohorts"]):
        pf, exterior, other, wrist = c["files"]
        source = hub.fetch(hub.FULL, pf)
        data = pq.read_table(
            source,
            columns=["episode_index", "frame_index", "action.cartesian_velocity", "action.gripper_position"],
        )
        e = np.asarray(data["episode_index"])
        v = np.array(data["action.cartesian_velocity"].to_pylist(), np.float32)
        grip = np.array(data["action.gripper_position"].to_pylist(), np.float32).reshape(-1, 1)
        u = np.concatenate([v, 1.0 - 2.0 * grip], 1)
        frame = np.asarray(data["frame_index"])
        inputs = []
        eligible = []
        removed = []
        for r, i in enumerate(c["ids"]):
            ix = np.flatnonzero(e == i)
            assert len(ix) == c["lengths"][r] and np.all(np.diff(ix) == 1)
            np.testing.assert_array_equal(frame[ix], np.arange(len(ix)))
            assert np.isfinite(u[ix]).all()
            marks = set(fingerprints(u[ix]))
            intersection = len(marks & keys)
            if intersection:
                removed.append([i, intersection])
                continue
            keys.update(marks)
            eligible.append(r)
            inputs.append(blocks(u[ix], c["offsets"][r]))
        ids = [c["ids"][r] for r in eligible]
        offsets = [c["offsets"][r] for r in eligible]
        evidence = dict(
            source=file_digest(source),
            prior=file_digest(ref),
            external=refs,
            prior_fingerprints=len(previous),
            removed=removed,
        )
        print("fingerprints", index, len(eligible), len(removed), flush=True)
        for view, video, times in zip(
            ["exterior", "other", "wrist"], [exterior, other, wrist], c["times"], strict=True
        ):
            path = hub.fetch(hub.FULL, video)
            starts = [times[r] + 2 * c["offsets"][r] for r in eligible]
            store(f"batch{index}_{view}", path, starts, ids, offsets, inputs, evidence)


if __name__ == "__main__":
    run()
