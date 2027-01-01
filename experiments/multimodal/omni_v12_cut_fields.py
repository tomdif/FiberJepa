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

from . import omni_v12_cut_reserve as registry
from .omni_v12_cache import file_digest, save_json

hub = registry.hub
ROOT = Path("scratch/v12_cut_features")
META = registry.OUT
WIDTH = 7


def field(a, b):
    f = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mu = cv2.mean(f)[:2]
    x = f - np.array(mu, np.float32)
    length = cv2.magnitude(x[..., 0], x[..., 1])[..., None]
    stats = np.concatenate([x, x * length, length, length**2, f], axis=-1)
    values = cv2.resize(stats, (WIDTH, WIDTH), interpolation=cv2.INTER_AREA)
    return np.arcsinh(values).astype(np.float16)


def extract(rgb, pairs):
    g = [cv2.cvtColor(v, cv2.COLOR_RGB2GRAY) for v in rgb]
    return np.stack([field(g[i], g[j]) for i, j in pairs])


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
    rgb = np.stack(
        [cv2.resize(z, (112, 112), interpolation=cv2.INTER_LINEAR) for arr in x for z in arr]
    ).reshape(len(ids), 11, 112, 112, 3)
    pairs = [(j, j + 1) for j in range(10)] + [(j + 1, j) for j in range(4, 10)]
    features = np.stack([extract(t, pairs) for t in rgb])
    assert features.shape == (len(ids), 16, 7, 7, 8) and np.isfinite(features).all()
    z = rgb[:, :5].reshape(len(ids), 5, 7, 16, 7, 16, 3).sum((3, 5), dtype=np.uint16)
    assert np.array_equal(z.sum((2, 3)), rgb[:, :5].sum((2, 3)))
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(
        tmp, flow=features, sums=z, commands=cmd, episode=np.array(ids), offset=np.array(offsets)
    )
    tmp.rename(path)
    save_json(
        dst,
        dict(
            name=name,
            code=file_digest(Path(__file__)),
            plan=file_digest(META / "plan.json"),
            video=file_digest(video),
            info=info,
            cv2=cv2.__version__,
            pairs=pairs,
            hashes=[hashlib.sha256(j.tobytes()).hexdigest() for j in rgb],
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
    cv2.ocl.setUseOpenCL(False)
    ROOT.mkdir(exist_ok=True, parents=True)
    plan = json.loads((META / "plan.json").read_text())
    assert plan["code"] == file_digest(Path(registry.__file__)) and plan["reference"] == hub.REF
    # Action-only comparisons against all previous real data, prior to image extraction.
    source = Path("scratch/droid100_real_robot/data/chunk-000/file-000.parquet")
    ref = META.parent.parent / "full_windows/droid1.json"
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
    older = json.loads((META.parent.parent / "holdout_cameras/plan.json").read_text())
    old = json.loads((META.parent.parent / "reserve_cameras/plan.json").read_text())
    prior_tri = META.parent.parent / "triview_cameras/plan.json"
    tri = json.loads(prior_tri.read_text())
    assert plan["parent"] == file_digest(prior_tri) and tri["parent"] == file_digest(
        META.parent.parent / "reserve_cameras/plan.json"
    )
    assert old["parent"] == file_digest(META.parent.parent / "holdout_cameras/plan.json")
    assert set(plan["excluded"]) == {i for p in (older, old, tri) for c in p["cohorts"] for i in c["ids"]}
    assert not set(plan["excluded"]).intersection(i for c in plan["cohorts"] for i in c["ids"])
    old["cohorts"].extend(older["cohorts"])
    old["cohorts"].extend(tri["cohorts"])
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
