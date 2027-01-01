"""Test Fiber-JEPA v3's built-in DISReg `motion_pred` head & 16x16 features on Quantile Clock."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiberjepa import clock, v3

from . import clock_features as cf
from . import clock_robust as cr
from . import tempo_scoring as score


@torch.inference_mode()
def evaluate_v3_clock(model, qc: clock.QuantileClock, split: str, mode: str):
    m, az = cr.VIEWS[split]
    files = sorted((cf.ROOT / "reaches").glob("*.npz"))
    out = {k: ([], []) for k in ("pixel_l1", "v3_sparse8", "v3_sparse16", "v3_disreg_motion")}
    codes = []
    for idx, fpath in enumerate(files):
        with np.load(fpath, allow_pickle=False) as d:
            raw = d["varied" if az else "fixed"][m]
            codes.append(d["codes"])
        fr = cr.perturb(raw, mode, seed=91000 + idx * 17)
        n, t = fr.shape[:2]

        pf = fr.reshape(n, t, -1).astype(np.float64)
        out["pixel_l1"][0].append(np.abs(pf[:, 1:] - pf[:, :-1]).sum(-1))
        out["pixel_l1"][1].append(np.abs(pf[:, 2:] - pf[:, :-2]).sum(-1))

        flat = torch.from_numpy(fr).flatten(0, 1)
        f16, f8 = v3.extract_rgb_multiscale(model, flat)  # [N*T, 48, 16, 16], [N*T, 96, 8, 8]
        v8 = f8.flatten(2).transpose(1, 2).reshape(n, t, 64, -1).numpy()
        s1, s2 = cr.sparse_patch_chords(v8, top_k=12)
        out["v3_sparse8"][0].append(s1)
        out["v3_sparse8"][1].append(s2)

        v16 = f16.flatten(2).transpose(1, 2).reshape(n, t, 256, -1).numpy()
        p1, p2 = cr.sparse_patch_chords(v16, top_k=32)
        out["v3_sparse16"][0].append(p1)
        out["v3_sparse16"][1].append(p2)

        # Native DISReg motion head: predicts clean temporal feature difference from noisy (f8_t, f8_{t+lag})!
        f8_seq = f8.reshape(n, t, f8.shape[1], 8, 8)
        m_res = []
        for lag in (1, 2):
            a = f8_seq[:, :-lag].reshape(-1, f8.shape[1], 8, 8)
            b = f8_seq[:, lag:].reshape(-1, f8.shape[1], 8, 8)
            diff = model.v3.motion_pred(torch.cat((a.float(), b.float()), dim=1))
            # Background-subtracted top-12 patch magnitude of denoised DISReg motion map
            mag = diff.flatten(2).norm(dim=1).reshape(n, t - lag, 64).numpy().astype(np.float64)
            bg = np.median(mag, axis=-1, keepdims=True)
            ex = np.maximum(0.0, mag - bg)
            top = np.partition(ex, -12, axis=-1)[..., -12:]
            m_res.append(top.sum(-1) + 1e-9)
        out["v3_disreg_motion"][0].append(m_res[0])
        out["v3_disreg_motion"][1].append(m_res[1])

    codes_arr = np.stack(codes)
    hold = np.isin(codes_arr, [1, 5])
    row, hits = {}, {}
    for k, (l1, l2) in out.items():
        one, two = np.stack(l1), np.stack(l2)
        w = clock.fractions(one, two)
        est = qc.read(w)
        h = (est.code == codes_arr).astype(float)
        hits[k] = h
        row[k] = dict(
            all=round(100.0 * float(h.mean()), 2),
            withheld=round(100.0 * float(h[hold].mean()), 2),
            alpha=round(float(clock.exponent(one, two).mean()), 3),
        )
    for k in ("v3_sparse16", "v3_disreg_motion"):
        row[f"{k}_minus_pixel_l1"] = score.interval((hits[k] - hits["pixel_l1"]).mean(1))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument(
        "--out", type=Path, default=Path("benchmarks/multimodal/scores/clock/v3_disreg_clock.json")
    )
    a = p.parse_args()
    torch.set_num_threads(4)
    bundle = v3.load(a.model, device="cpu")
    qc = clock.QuantileClock.fit(cf.read("teach")["wrist_power"])
    summary = {"model": a.model.stem, "sha256": bundle.info["sha256"]}
    for mode in ("clean", "flicker", "flicker_noise"):
        summary[mode] = {}
        for split in ("both", "arc"):
            res = evaluate_v3_clock(bundle.model, qc, split, mode)
            summary[mode][split] = res
            print(
                f"{mode:13s} {split:5s}",
                {k: f"{v['all']}% (hold={v['withheld']}%)" for k, v in res.items() if "all" in v},
                flush=True,
            )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved", a.out, flush=True)


if __name__ == "__main__":
    main()
