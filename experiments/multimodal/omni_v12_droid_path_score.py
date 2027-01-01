"""Frozen DROID path evaluation. No robot interface or external command.
There are two input streams: images -> planner, recorded states -> scorer.
The experimental arm is the unscaled 8500-step Arc. Inverse-only training,
the chord, zero action and a mismatched goal are diagnostics.
"""

import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_droid_arc as module
from .omni_v12_droid_arc import SEEDS, Arc, dataset_index, diff, path, score, validation
from .omni_v12_droid_path_cache import BASE, CLIPS, OUT, SHARDS, SIZE, UP, digest, load, save

REV = "3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7"
ARMS = ["arc_three", "inverse_three"]
STEP = 8500


def benchmark_inputs():
    import decord

    decord.bridge.set_bridge("native")
    images = []
    provenance = []
    for r in load(CLIPS):
        root = BASE / r["episode_path"]
        meta = load(next(root.glob("metadata*.json")))
        assert r["view_idx"] == 0 and r["camera_view"] == "left_mp4_path"
        video = root / "recordings/MP4" / meta[r["camera_view"]].split("/")[-1]
        idx = np.array(r["indices"])
        assert len(idx) == 37 and (np.diff(idx) == 3).all()
        decoder = decord.VideoReader(str(video), ctx=decord.cpu(0), num_threads=1)
        decoder.seek(0)
        frames = decoder.get_batch(idx).asnumpy()[[0, -1]]
        raw = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
        h, w = raw.shape[-2:]
        assert w >= h
        left = (w - h) // 2
        centered = raw[..., left : left + h]
        thumb = F.interpolate(
            centered, size=(256, 256), mode="bilinear", align_corners=False, antialias=False
        )
        pair = (
            (F.interpolate(thumb, size=(SIZE, SIZE), mode="area") * 255.0).round().byte().permute(0, 2, 3, 1)
        )
        images.append(pair)
        provenance.append(
            dict(
                video=digest(video),
                pair=hashlib.sha256(frames.tobytes()).hexdigest(),
                pose=digest(root / "trajectory.h5"),
                thumb=hashlib.sha256(pair.numpy().tobytes()).hexdigest(),
            )
        )
    return torch.stack(images), provenance


def benchmark_answers():
    gt = []
    for r in load(CLIPS):
        with h5py.File(BASE / r["episode_path"] / "trajectory.h5", "r") as f:
            data = f["observation/robot_state"]
            idx = np.array(r["indices"])
            p = np.c_[data["cartesian_position"][idx], data["gripper_position"][idx]]
        gt.append(diff(p))
    return np.array(gt, dtype=np.float32)


def prepare(which):
    assert (
        subprocess.check_output(["git", "-C", str(UP.parent), "rev-parse", "HEAD"], text=True).strip() == REV
    )
    subprocess.run(["git", "-C", str(UP.parent), "diff", "--quiet", "HEAD", "--", "."], check=True)
    rows = dataset_index(SHARDS)
    procedure = dict(
        arm=which,
        weights={},
        revision=REV,
        metric=digest(UP / "traj_metrics.py"),
        data=digest(CLIPS),
        actor=digest(Path(module.__file__)),
        evaluator=digest(Path(__file__)),
        step=STEP,
        primary="arc_three/curve",
        inputs="First and last centered images only. Deterministic. Six equal-duration piecewise linear segments.",
    )
    for arm in ARMS:
        p = load(OUT / arm / "plan.json")
        assert p["source"] == procedure["actor"] and p["steps"] == STEP and p["jepa"] == (arm == ARMS[0])
        assert p["seeds"] == SEEDS and p["indexes"] == {
            str(k): digest(OUT / f"cache_{k:02}.json") for k in SHARDS
        }
        for s in SEEDS:
            ck = OUT / arm / f"s{s}_{STEP}.pt"
            sha = digest(ck)
            assert sha == load(ck.with_suffix(".json"))["weights"]
            procedure["weights"][f"{arm}/{s}"] = sha
    output = OUT / f"eval_{which}"
    lock = output / "plan.json"
    if lock.exists():
        assert load(lock) == procedure
    else:
        save(lock, procedure)
    return output, rows


@torch.inference_mode()
def plans(images):
    plans = {}
    for arm in ARMS:
        for seed in SEEDS:
            net = Arc()
            m = torch.load(OUT / arm / f"s{seed}_{STEP}.pt", map_location="cpu", weights_only=True)
            net.load_state_dict(m["state"])
            net.eval()
            for swapped in [False, True]:
                x = images if not swapped else torch.stack([images[:, 0], images[:, 1].roll(1, 0)], dim=1)
                t = time.perf_counter()
                cp, cr = map(torch.cat, zip(*(net(w) for w in x.split(32))))
                ms = 1000 * (time.perf_counter() - t) / len(x)
                for kind, mix in [("other_goal", 1.0)] if swapped else [("curve", 1.0), ("chord", 0.0)]:
                    a = path(cp.numpy(), cr.numpy(), mix=mix)
                    assert a.shape == (len(images), 36, 7) and np.isfinite(a).all()
                    plans[f"{arm}/{seed}/{kind}"] = (a, ms)
    return plans


def evaluate(which):
    torch.set_num_threads(1)
    output, rows = prepare(which)
    sys.path.insert(0, str(UP))
    from traj_metrics import frechet_skill_over_floor

    if which == "bench":
        images, ids = benchmark_inputs()
    else:
        images, gt, ids = validation(rows, "reserve")
    result = plans(images)
    if which == "bench":
        gt = benchmark_answers()
    save(output / "clips.json", dict(ids=ids, gt_xyz=gt[..., :3].tolist(), plan=digest(output / "plan.json")))
    for key, (act, ms) in result.items():
        vals, h = score(act, gt)
        if which == "bench":
            native = np.array([frechet_skill_over_floor(a, b) for a, b in zip(act, gt, strict=True)])
            np.testing.assert_allclose(vals, native[:, 0], atol=1e-9)
            np.testing.assert_allclose(h, native[:, 2], atol=1e-9)
            vals = native[:, 0]
        print(
            which,
            key,
            len(vals),
            round(float(np.nanmean(vals)) * 100, 3),
            "moving",
            round(float(np.nanmean(vals[h >= 0.08])) * 100, 2),
            "median",
            round(float(np.nanmedian(vals)) * 100, 2),
        )
        save(
            output / (key.replace("/", "_") + ".json"),
            dict(
                key=key,
                ms=ms,
                floor=h.tolist(),
                actions=act.tolist(),
                skill=[float(v) if np.isfinite(v) else None for v in vals],
                clips=digest(output / "clips.json"),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--which", choices=["bench", "reserve"], required=True)
    evaluate(p.parse_args().which)
