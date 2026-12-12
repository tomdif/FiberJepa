"""Evaluate frozen robot planners against independently logged paths.

See benchmarks/droid/README.md for split boundaries. No trajectory or gripper information
is passed into the plan function when computing an evaluation.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiber.droid import load
from fiber.evaluate import save_result, sha
from fiber.trajectory import groups, metrics
from scripts.train_droid import files

HJ = Path("research/H-JEPA/h_jepa").resolve()
MANIFEST = HJ / "droid_assets/droid_clips_waypoint_curated16v2_5fps_gw36.json"


def clip_set(split):
    if split == "curated":
        # Use their reader, 4x video clock, frozen exact clip indices, no retries.
        sys.path.insert(0, str(HJ))
        from droid_data import DROIDClipReader
        from droid_eval import _center_square_crop

        ds = DROIDClipReader(
            None, ["left_mp4_path"], 37, 5, frozen_clips=str(MANIFEST), deterministic_getitem=True
        )
        images, actions, idx = [], [], []
        assert len(ds) == 16
        for i in range(16):
            obs, a, _, _, env_info = ds[i]
            x = _center_square_crop(obs["visual"][[0, -1]].float())
            x = F.interpolate(
                x, size=(256, 256), mode="bilinear", align_corners=False, antialias=False
            )
            x = F.avg_pool2d(x, 2).permute(0, 2, 3, 1).round().byte()
            images.append(x.numpy())
            actions.append(a[:36].numpy())
            idx.append(
                [
                    i,
                    0,
                    4,
                    int(env_info["grasp_pos"])
                    if env_info and env_info.get("grasp_pos") is not None
                    else -1,
                    0,
                ]
            )
        return np.stack(images), np.stack(actions), np.array(idx)
    out = []
    for p in files(split):
        with np.load(p.with_suffix(".npz")) as v:
            rows, action = v["rows"], v["actions"]
        # One left-camera window of each type per episode. Keep positive
        # gripper-closing windows separate from unconditional windows.
        j = (rows[:, 1] == 0) & (rows[:, 2] <= 1)
        if j.any():
            x = np.load(p.with_suffix(".npy"), mmap_mode="r")
            im = np.array(x[np.flatnonzero(j)[:, None], [0, -1]])
            out.append((im, action[j], rows[j]))
    result = tuple(np.concatenate(v) for v in zip(*out))
    assert len(np.unique(result[2][:, [0, 2]], axis=0)) == len(result[0])
    return result


def reference(a, b, idx, split):
    sys.path.insert(0, str(HJ))
    from traj_metrics import frechet_skill_over_floor

    m = metrics(a, b)
    for i in range(min(len(a), 16)):
        r = frechet_skill_over_floor(a[i], b[i])
        assert np.allclose(
            [m[k][i] for k in ("skill", "frechet", "floor")],
            r,
            rtol=1e-10,
            atol=1e-11,
            equal_nan=True,
        )
    if split == "curated":
        from droid_eval import clip_metrics

        rows = []
        for j, (p, g) in enumerate(zip(a, b)):
            row = clip_metrics(torch.from_numpy(p), torch.from_numpy(g), int(idx[j, 3]))
            assert np.isclose(m["skill"][j], row["frechet/skill"], atol=1.0e-10, equal_nan=True)
            rows.append(dict(clip=j, **row))
        return rows


@torch.inference_mode()
def predict(net, rgb, device, bs, correction):
    guess = []
    for i in range(0, len(rgb), bs):
        pair = torch.as_tensor(rgb[i : i + bs], device=device)
        guess.append(net.plan(pair, correction).cpu().numpy())
    return np.concatenate(guess)


def run(models, tag, split, device, bs, correction, shrink, grid):
    if grid and split != "dev":
        raise ValueError("No sweep outside development")
    t = time.monotonic()
    rgb, actions, ids = clip_set(split)
    print(split, "windows", len(ids), "secs", round(time.monotonic() - t, 1), flush=True)
    base = Path("results/droid") / split
    base.mkdir(parents=True, exist_ok=True)
    for path in models:
        model = load(path, device)
        cfg = torch.load(path, map_location="cpu", weights_only=True)
        sd = cfg["seed"]
        name = f"{tag}_s{sd}"
        for c in [0.0, 0.5, 1.0] if grid else [correction]:
            raw = predict(model, rgb, device, bs, c)
            for sh in [0.5, 0.75, 0.90, 1.0] if grid else [shrink]:
                a = raw.copy()
                a[:, :, :3] *= sh
                m = metrics(a, actions)
                agg = groups(m, ids)
                print(
                    name,
                    c,
                    sh,
                    {
                        k: [
                            round(v[j], 4)
                            for j in ["skill", "median", "normalized", "frechet", "end_l1"]
                        ]
                        for k, v in agg.items()
                    },
                    flush=True,
                )
                if grid:
                    continue
                ref = reference(a, actions, ids, split)
                info = dict(
                    split=split,
                    name=name,
                    seed=sd,
                    model=sha(path),
                    train=cfg["info"],
                    source=sha("fiber/droid.py"),
                    variant=cfg["variant"],
                    correction=c,
                    shrink=sh,
                    parameters=sum(p.numel() for p in model.parameters()),
                    agg=agg,
                    reference=ref,
                )
                if split == "curated":
                    info.update(manifest=sha(MANIFEST), official_metric=sha(HJ / "traj_metrics.py"))
                np.savez_compressed(base / f"{name}.npz", ids=ids, planned=a, truth=actions, **m)
                save_result(base / f"{name}.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--split", choices=["dev", "confirm", "curated"], default="dev")
    p.add_argument("--device", default="cuda")
    p.add_argument("--tag", default="fiber")
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--grid", action="store_true")
    p.add_argument("--correction", type=float, default=0.0)
    p.add_argument("--shrink", type=float, default=1.0)
    torch.set_num_threads(2)
    run(**vars(p.parse_args()))
