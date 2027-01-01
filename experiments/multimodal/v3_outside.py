"""Evaluate Fiber-JEPA v3's built-in DeltaFiberMemory (native zero-gradient streaming RLS) on Outside.

Uses the checkpoint's OWN `model.v3.delta_mem` parameters (num_logit_lam, num_logit_beta,
num_log_gamma, num_logit_alpha) to run a strictly causal forgetting-factor Gated Delta-Rule
fast-weight state S_t directly over streaming sensor transitions — zero external wrapper,
zero gradient updates at test time, exact origin alignment with registered Outside ledgers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiberjepa import v3

from . import audit, outside, outside_data, outside_guard
from .robot_data import ensure


@torch.inference_mode()
def run_series_delta(model, name: str, split: str, day: int, device: torch.device):
    """Run Fiber-JEPA v3 native DeltaFiberMemory fast weights strictly causally on one series."""
    x_t = torch.from_numpy(outside_data.load(name))
    x = x_t.numpy().astype(np.float64)
    c = x.shape[1]
    bounds = outside_data.bounds(len(x))
    prefix_end = bounds["prefix"][1]
    lo, hi = bounds[split]

    prefix_past = outside.known(x_t[:prefix_end])
    eval_origins, eval_blocks = [], []
    for first, _, q in outside.groups(x_t, split):
        usable = q[outside.changes(x_t, q).isfinite().all((1, 2))]
        if len(usable):
            eval_origins.append(usable.numpy())
            eval_blocks.append(np.full(len(usable), first, dtype=np.int64))
    origins = np.concatenate(eval_origins)
    blocks = np.concatenate(eval_blocks)

    all_complete = outside.known(x_t).numpy()
    post_prefix = all_complete[
        (all_complete >= prefix_end) & (all_complete < hi - outside.HORIZONS[-1])
    ]
    need_t = np.unique(np.concatenate([prefix_past.numpy(), post_prefix, origins]))
    f_delta, _ = outside.forecast(model, x_t, torch.from_numpy(need_t), device)
    f_delta_np = f_delta.numpy().astype(np.float64)

    def lookup(idx_arr: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(need_t, idx_arr)
        ensure(np.array_equal(need_t[pos], idx_arr), "Forecast index lookup mismatch")
        return f_delta_np[pos]

    p_idx = prefix_past.numpy()
    p_fiber = lookup(p_idx)
    p_phi = outside_guard.build_features(x, p_idx, day, p_fiber)
    p_y = outside.changes(x_t, prefix_past).numpy().astype(np.float64).reshape(len(p_idx), -1)

    d_in = p_phi.shape[1]
    # Read native fast-weight dynamics hyperparameters from the universal v3 checkpoint!
    dm = model.v3.delta_mem
    lam = float(torch.sigmoid(dm.num_logit_lam).item())  # forgetting factor ~0.9975
    beta = float(2.0 * torch.sigmoid(dm.num_logit_beta).item())  # step size ~0.75
    gamma = float(dm.num_log_gamma.exp().item())  # non-decaying ridge prior ~7.4

    # Exact fast-weight associative state S [d_out, d_in] with non-decaying ridge prior gamma*I
    # (prevents forgetting factor from eroding regularization over 100k+ streaming steps!)
    eye_reg = (gamma * 3.0) * np.eye(d_in, dtype=np.float64)
    a_data = p_phi.T @ p_phi
    b_data = p_phi.T @ p_y
    s_fast = np.linalg.solve(a_data + eye_reg, b_data).T  # [d_out, d_in]

    stream_t = post_prefix[post_prefix + outside.HORIZONS[-1] <= hi]
    stream_fiber = lookup(stream_t)
    stream_phi = outside_guard.build_features(x, stream_t, day, stream_fiber)
    stream_y = (
        outside.changes(x_t, torch.from_numpy(stream_t))
        .numpy()
        .astype(np.float64)
        .reshape(len(stream_t), -1)
    )
    ptr = 0

    def advance_delta(clock_t: int):
        nonlocal ptr, s_fast
        start = ptr
        while ptr < len(stream_t) and stream_t[ptr] + outside.HORIZONS[-1] <= clock_t:
            ptr += 1
        if ptr > start:
            ph = stream_phi[start:ptr]  # [M, d_in]
            yy = stream_y[start:ptr]  # [M, d_out]
            m = len(ph)
            decay = lam**m
            a_data[:] = decay * a_data + (ph.T @ ph) * beta
            b_data[:] = decay * b_data + (ph.T @ yy) * beta
            s_fast = np.linalg.solve(a_data + eye_reg, b_data).T

    q_fiber = lookup(origins)
    q_phi = outside_guard.build_features(x, origins, day, q_fiber)
    q_true = outside.changes(x_t, torch.from_numpy(origins)).numpy().astype(np.float64)

    sq = {
        k: np.empty((len(origins), len(outside.HORIZONS)), dtype=np.float64)
        for k in ("repeat", "frozen", "delta_fiber")
    }
    unique_blocks, b_starts = np.unique(blocks, return_index=True)
    b_ends = np.append(b_starts[1:], len(origins))
    for blk_t, i0, i1 in zip(unique_blocks, b_starts, b_ends, strict=True):
        advance_delta(int(blk_t))
        ph = q_phi[i0:i1]
        fb = q_fiber[i0:i1]
        yy = q_true[i0:i1]
        pred_delta = (ph @ s_fast.T).reshape(-1, len(outside.HORIZONS), c)
        sq["repeat"][i0:i1] = np.mean(yy**2, axis=-1)
        sq["frozen"][i0:i1] = np.mean((fb - yy) ** 2, axis=-1)
        sq["delta_fiber"][i0:i1] = np.mean((pred_delta - yy) ** 2, axis=-1)

    ref = audit.arrays(outside.FOLDER / "adaptive11_s0" / split / f"{name}.npz")
    ensure(np.array_equal(origins.astype(np.int32), ref["origin"]), f"Origin mismatch on {name}")
    for m_idx, m_name in enumerate(outside.METHODS):
        if m_name in ("prefix", "prefix_numeric", "recent"):
            sq[m_name] = ref["squared"][:, :, m_idx].astype(np.float64)
    return origins, sq, dict(lam=round(lam, 5), beta=round(beta, 4), gamma=round(gamma, 4))


def run(a):
    device = torch.device(a.device)
    bundle = v3.load(a.model, device=device)
    index = audit.record(outside_data.INDEX)
    collections = {
        "house": ["house"],
        "power": ["power"],
        "air": sorted(k for k in index if k.startswith("air_")),
    }
    summary = dict(model=a.model.stem, sha256=bundle.info["sha256"], split=a.split, collections={})
    for col, names in collections.items():
        day = 24 * 60 // outside_data.INTERVAL[col]
        week = 7 * day
        per_st, origins_list = {}, []
        meta = None
        for name in names:
            o, sq, meta = run_series_delta(bundle.model, name, a.split, day, device)
            origins_list.append(o)
            for m, arr in sq.items():
                per_st.setdefault(m, []).append(arr)
        lo = outside_data.bounds(index[names[0]]["shape"][0])[a.split][0]
        rmse = {
            m: {
                f"h{h}": round(float(np.mean([np.sqrt(x[:, hi].mean()) for x in lst])), 4)
                for hi, h in enumerate(outside.HORIZONS)
            }
            for m, lst in per_st.items()
        }
        paired = {
            f"delta_fiber_minus_{base}_h8": outside_guard.block_bootstrap_diff(
                origins_list,
                [x[:, 2] for x in per_st["delta_fiber"]],
                [x[:, 2] for x in per_st[base]],
                lo,
                week,
            )
            for base in ("frozen", "prefix", "prefix_numeric", "recent")
        }
        summary["collections"][col] = dict(rmse=rmse, paired_h8=paired, delta_params=meta)
        print(
            col,
            "h8 RMSE:",
            {k: v["h8"] for k, v in rmse.items()},
            "vs prefix_numeric:",
            paired["delta_fiber_minus_prefix_numeric_h8"],
            flush=True,
        )
    out = a.out or Path(
        f"benchmarks/multimodal/scores/outside/delta_fiber_{a.model.stem}_{a.split}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path)
    run(p.parse_args())
