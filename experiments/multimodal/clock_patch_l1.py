"""Test Spatial Group-L1 Fiber patch chords vs L2 video and pixel L1 on clean & perturbed clock."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal
from fiber.multimodal.signals import parse
from fiberjepa import clock

from ..packing import press
from . import clock_features as cf
from . import tempo_scoring as score

SPLITS = ("reference", "angle", "pace", "both", "arc")


def group_l1_chords(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spatial Group-L1 chord: sum_p ||f_{t+lag, p} - f_{t, p}||_2 across spatial patches."""
    # tokens: [N, T, P, D]
    x = tokens.astype(np.float64)
    d1 = np.linalg.norm(x[:, 1:] - x[:, :-1], axis=-1).sum(-1)
    d2 = np.linalg.norm(x[:, 2:] - x[:, :-2], axis=-1).sum(-1)
    return d1, d2


def l1_chords(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xf = x.astype(np.float64)
    return (
        np.abs(xf[:, 1:] - xf[:, :-1]).sum(-1),
        np.abs(xf[:, 2:] - xf[:, :-2]).sum(-1),
    )


def perturb_frames(frames: np.ndarray, mode: str, seed: int) -> np.ndarray:
    """Apply realistic camera perturbations that preserve the physical arm motion."""
    if mode == "clean":
        return frames
    rng = np.random.default_rng(seed)
    x = frames.astype(np.float32)
    n, t, h, w, c = x.shape
    if mode == "flicker":
        # Smooth sinusoidal + random ambient lighting gain/offset drift across frames
        phase = rng.uniform(0, 2 * np.pi, size=(n, 1))
        ts = np.arange(t)[None, :]
        gain = 1.0 + 0.14 * np.sin(2 * np.pi * ts / 11.0 + phase) + rng.normal(0, 0.03, (n, t))
        off = rng.normal(0, 8.0, (n, t))
        x = (x - 128.0) * gain[:, :, None, None, None] + 128.0 + off[:, :, None, None, None]
    elif mode == "noise":
        # Sensor read noise (sigma=12/255)
        x = x + rng.normal(0, 12.0, size=x.shape)
    elif mode == "flicker_noise":
        phase = rng.uniform(0, 2 * np.pi, size=(n, 1))
        ts = np.arange(t)[None, :]
        gain = 1.0 + 0.12 * np.sin(2 * np.pi * ts / 9.0 + phase) + rng.normal(0, 0.025, (n, t))
        x = (x - 128.0) * gain[:, :, None, None, None] + 128.0 + rng.normal(0, 8.0, size=x.shape)
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


VIEWS = {"reference": (0, 0), "angle": (0, 1), "pace": (1, 0), "both": (1, 1), "arc": (2, 1)}


@torch.inference_mode()
def extract_split(net, split: str, mode: str = "clean"):
    """Extract video L2, video Group-L1 (4x4), stem8 Group-L1 (8x8), and pixel L1 chords."""
    m, az = VIEWS[split]
    root = cf.ROOT / "reaches"
    files = sorted(root.glob("*.npz"))
    out = {k: ([], []) for k in ("video_l2", "video_gl1", "stem8_gl1", "video_l1", "pixel_l1")}
    codes = []
    for idx, fpath in enumerate(files):
        with np.load(fpath, allow_pickle=False) as d:
            frames = d["varied" if az else "fixed"][m]  # [6, 29, 64, 64, 3]
            codes.append(d["codes"])
        frames = perturb_frames(frames, mode, seed=91000 + idx * 17)
        n, t = frames.shape[:2]
        flat = torch.from_numpy(frames).flatten(0, 1)
        rgb = Signal.now(flat)
        vals, _ = net.world.encoder.sensors.content("rgb", parse("rgb", rgb))
        # vals: [N*T, 16, 192]
        v4 = vals.reshape(n, t, 16, -1).numpy()
        # Extract 8x8 intermediate feature map before stride-16 downsample
        img = flat.permute(0, 3, 1, 2).float() * (1.0 / 127.5) - 1.0
        f8 = net.world.encoder.sensors.rgb.stem[:11](img)  # [N*T, 96, 8, 8]
        v8 = f8.flatten(2).transpose(1, 2).reshape(n, t, 64, -1).numpy()

        pix = frames.reshape(n, t, -1)
        d_vl2 = clock.changes(v4.reshape(n, t, -1))
        d_vgl1 = group_l1_chords(v4)
        d_s8gl1 = group_l1_chords(v8)
        d_vl1 = l1_chords(v4.reshape(n, t, -1))
        d_pl1 = l1_chords(pix)
        for k, pair in (
            ("video_l2", d_vl2),
            ("video_gl1", d_vgl1),
            ("stem8_gl1", d_s8gl1),
            ("video_l1", d_vl1),
            ("pixel_l1", d_pl1),
        ):
            out[k][0].append(pair[0])
            out[k][1].append(pair[1])
    res = {k: (np.stack(v[0]), np.stack(v[1])) for k, v in out.items()}
    return res, np.stack(codes)


def run(a):
    torch.set_num_threads(2)
    net = press.system()
    # Fit the EXACT frozen QuantileClock on teach wrist chords (identical to clock_report.py!)
    teach = cf.read("teach")
    model = clock.QuantileClock.fit(teach["wrist_power"])

    summary = {}
    for mode in a.modes:
        summary[mode] = {}
        for split in a.splits:
            chords, codes = extract_split(net, split, mode=mode)
            row = {}
            hits_by = {}
            for k, (one, two) in chords.items():
                exp_mean = float(clock.exponent(one, two).mean())
                w = clock.fractions(one, two)
                est = model.read(w)
                hit = (est.code == codes).astype(float)
                hits_by[k] = hit
                # Withheld slow-smooth (1) and fast-smooth (5)
                hold = np.isin(codes, [1, 5])
                row[k] = dict(
                    all=round(100.0 * float(hit.mean()), 2),
                    all_n=int(hit.sum()),
                    withheld=round(100.0 * float(hit[hold].mean()), 2),
                    withheld_n=int(hit[hold].sum()),
                    mean_alpha=round(exp_mean, 3),
                )
            # Paired bootstrap: stem8_gl1 vs video_l2 and vs pixel_l1
            row["stem8_gl1_minus_video_l2_all"] = score.interval(
                (hits_by["stem8_gl1"] - hits_by["video_l2"]).mean(1)
            )
            row["stem8_gl1_minus_pixel_l1_all"] = score.interval(
                (hits_by["stem8_gl1"] - hits_by["pixel_l1"]).mean(1)
            )
            row["video_gl1_minus_video_l2_all"] = score.interval(
                (hits_by["video_gl1"] - hits_by["video_l2"]).mean(1)
            )
            summary[mode][split] = row
            print(
                f"{mode:13s} {split:9s}",
                {
                    k: f"{v['all']}% (a={v['mean_alpha']})"
                    for k, v in row.items()
                    if isinstance(v, dict) and "all" in v
                },
                flush=True,
            )
    out = Path("benchmarks/multimodal/scores/clock/patch_l1_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--splits", nargs="+", default=("both", "arc"))
    p.add_argument("--modes", nargs="+", default=("clean", "flicker", "flicker_noise"))
    run(p.parse_args())
