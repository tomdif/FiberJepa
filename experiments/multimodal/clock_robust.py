"""Lighting- and noise-invariant Sparse-Patch Quantile Clock (zero learned parameters)."""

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

VIEWS = {"reference": (0, 0), "angle": (0, 1), "pace": (1, 0), "both": (1, 1), "arc": (2, 1)}


def sparse_patch_chords(tokens: np.ndarray, top_k: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Background-subtracted sparse spatial patch chord: sum of top-k excess patch deltas.

    Under global lighting drift or spatially uniform sensor noise, background patches
    shift together by ~median_p(delta_p). Subtracting the spatial median and summing
    the top-k excess patch changes isolates the moving physical arm cleanly.
    """
    x = tokens.astype(np.float64)  # [N, T, P, D]
    # Per-frame, per-patch L2 normalization removes global multiplicative gain
    x_norm = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)
    res = []
    for lag in (1, 2):
        # [N, T-lag, P]
        d = np.linalg.norm(x_norm[:, lag:] - x_norm[:, :-lag], axis=-1)
        bg = np.median(d, axis=-1, keepdims=True)
        excess = np.maximum(0.0, d - bg)
        k = min(top_k, excess.shape[-1])
        top = np.partition(excess, -k, axis=-1)[..., -k:]
        res.append(top.sum(-1) + 1e-9)
    return res[0], res[1]


def zscore_frames(frames: np.ndarray) -> np.ndarray:
    """Per-frame spatial z-score mapped back to uint8 to cancel global gain/offset flicker."""
    xf = frames.astype(np.float32)
    mean = xf.mean(axis=(2, 3), keepdims=True)
    std = xf.std(axis=(2, 3), keepdims=True)
    z = (xf - mean) / np.maximum(std, 1.0)
    return np.clip(np.round(z * 48.0 + 128.0), 0, 255).astype(np.uint8)


def perturb(frames: np.ndarray, mode: str, seed: int) -> np.ndarray:
    if mode == "clean":
        return frames
    rng = np.random.default_rng(seed)
    x = frames.astype(np.float32)
    n, t = x.shape[:2]
    if mode == "flicker":
        phase = rng.uniform(0, 2 * np.pi, size=(n, 1))
        ts = np.arange(t)[None, :]
        gain = 1.0 + 0.14 * np.sin(2 * np.pi * ts / 11.0 + phase) + rng.normal(0, 0.03, (n, t))
        off = rng.normal(0, 8.0, (n, t))
        x = (x - 128.0) * gain[:, :, None, None, None] + 128.0 + off[:, :, None, None, None]
    elif mode == "flicker_noise":
        phase = rng.uniform(0, 2 * np.pi, size=(n, 1))
        ts = np.arange(t)[None, :]
        gain = 1.0 + 0.12 * np.sin(2 * np.pi * ts / 9.0 + phase) + rng.normal(0, 0.025, (n, t))
        x = (x - 128.0) * gain[:, :, None, None, None] + 128.0 + rng.normal(0, 8.0, size=x.shape)
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


@torch.inference_mode()
def evaluate_mode(world, model: clock.QuantileClock, split: str, mode: str):
    m, az = VIEWS[split]
    files = sorted((cf.ROOT / "reaches").glob("*.npz"))
    out = {
        k: ([], [])
        for k in ("pixel_l1", "pixel_z_l1", "fiber_l2", "fiber_sparse8", "fiber_z_sparse8")
    }
    codes = []
    for idx, fpath in enumerate(files):
        with np.load(fpath, allow_pickle=False) as d:
            raw = d["varied" if az else "fixed"][m]
            codes.append(d["codes"])
        fr = perturb(raw, mode, seed=91000 + idx * 17)
        fr_z = zscore_frames(fr)
        n, t = fr.shape[:2]

        # Raw pixel L1 & z-scored pixel L1
        for name, arr in (("pixel_l1", fr), ("pixel_z_l1", fr_z)):
            pf = arr.reshape(n, t, -1).astype(np.float64)
            out[name][0].append(np.abs(pf[:, 1:] - pf[:, :-1]).sum(-1))
            out[name][1].append(np.abs(pf[:, 2:] - pf[:, :-2]).sum(-1))

        # Fiber features (4x4 L2, 8x8 sparse background-subtracted on raw and z-scored frames)
        flat = torch.from_numpy(fr).flatten(0, 1)
        vals, _ = world.encoder.sensors.content("rgb", parse("rgb", Signal.now(flat)))
        d1, d2 = clock.changes(vals.reshape(n, t, -1).numpy())
        out["fiber_l2"][0].append(d1)
        out["fiber_l2"][1].append(d2)

        for name, f_in in (
            ("fiber_sparse8", flat),
            ("fiber_z_sparse8", torch.from_numpy(fr_z).flatten(0, 1)),
        ):
            img = f_in.permute(0, 3, 1, 2).float() * (1.0 / 127.5) - 1.0
            f8 = world.encoder.sensors.rgb.stem[:11](img)  # [N*T, 96, 8, 8]
            v8 = f8.flatten(2).transpose(1, 2).reshape(n, t, 64, -1).numpy()
            s1, s2 = sparse_patch_chords(v8, top_k=12)
            out[name][0].append(s1)
            out[name][1].append(s2)

    codes_arr = np.stack(codes)
    hold = np.isin(codes_arr, [1, 5])
    row = {}
    hits = {}
    for k, (l1, l2) in out.items():
        one, two = np.stack(l1), np.stack(l2)
        w = clock.fractions(one, two)
        est = model.read(w)
        h = (est.code == codes_arr).astype(float)
        hits[k] = h
        row[k] = dict(
            all=round(100.0 * float(h.mean()), 2),
            withheld=round(100.0 * float(h[hold].mean()), 2),
            alpha=round(float(clock.exponent(one, two).mean()), 3),
        )
    row["fiber_z_sparse8_minus_pixel_l1"] = score.interval(
        (hits["fiber_z_sparse8"] - hits["pixel_l1"]).mean(1)
    )
    row["fiber_z_sparse8_minus_pixel_z_l1"] = score.interval(
        (hits["fiber_z_sparse8"] - hits["pixel_z_l1"]).mean(1)
    )
    row["fiber_z_sparse8_minus_fiber_l2"] = score.interval(
        (hits["fiber_z_sparse8"] - hits["fiber_l2"]).mean(1)
    )
    return row


def run(a):
    from fiber.multimodal import load_checkpoint

    torch.set_num_threads(4)
    if a.model is not None:
        world = load_checkpoint(a.model, device="cpu").model.eval()
        tag = a.model.stem
    else:
        world = press.system().world.eval()
        tag = "kinetic"
    teach = cf.read("teach")
    model = clock.QuantileClock.fit(teach["wrist_power"])
    summary = {"model": tag}
    for mode in a.modes:
        summary[mode] = {}
        for split in a.splits:
            res = evaluate_mode(world, model, split, mode)
            summary[mode][split] = res
            print(
                f"{tag} {mode:13s} {split:5s}",
                {
                    k: f"{v['all']}% (hold={v['withheld']}%)"
                    for k, v in res.items()
                    if isinstance(v, dict) and "all" in v
                },
                flush=True,
            )
    out = a.out or Path("benchmarks/multimodal/scores/clock/robust_clock_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--splits", nargs="+", default=("both", "arc"))
    p.add_argument("--modes", nargs="+", default=("clean", "flicker", "flicker_noise"))
    run(p.parse_args())
