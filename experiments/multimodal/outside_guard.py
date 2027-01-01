"""Evaluate zero-gradient OnlineGuard (Causal RLS + Exact-Regret Bayesian Mixture) on Outside."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint
from fiberjepa.online_guard import BayesianMixtureGuard, CausalRLS

from . import audit, outside, outside_data
from .robot_data import ensure

LAGS = (1, 2, 4, 8, 16, 32, 63)


def build_features(x: np.ndarray, t: np.ndarray, day: int, fiber_delta: np.ndarray) -> np.ndarray:
    """Strictly causal compact features at origins t: [1, last, lag_deltas, diurnal_delta, fiber]."""
    last = x[t]  # [N, C]
    n, c = last.shape
    lag_list = []
    for lg in LAGS:
        prev = x[t - lg]
        diff = np.nan_to_num(prev - last, nan=0.0)
        lag_list.append(diff)
    # Strictly causal diurnal feature: value 1 day ago minus current, plus availability mask
    day_idx = t - day
    valid_day = (day_idx >= 0) & np.isfinite(x[np.maximum(day_idx, 0)]).all(-1)
    day_prev = x[np.maximum(day_idx, 0)]
    day_delta = np.where(valid_day[:, None], np.nan_to_num(day_prev - last, nan=0.0), 0.0)
    # Clip extreme outlier spikes for numerical stability in RLS
    blocks = [
        np.ones((n, 1), dtype=np.float64),
        np.clip(last, -6.0, 6.0),
        np.clip(np.concatenate(lag_list, axis=1), -6.0, 6.0),
        np.clip(day_delta, -6.0, 6.0),
        np.clip(fiber_delta.reshape(n, -1), -6.0, 6.0),
    ]
    return np.concatenate(blocks, axis=1).astype(np.float64)


@torch.inference_mode()
def run_series(model, name: str, split: str, day: int, device: torch.device, *, cfg: dict):
    """Run strictly causal OnlineGuard on one series and verify exact matched origins."""
    x_t = torch.from_numpy(outside_data.load(name))
    x = x_t.numpy().astype(np.float64)
    c = x.shape[1]
    bounds = outside_data.bounds(len(x))
    prefix_end = bounds["prefix"][1]
    lo, hi = bounds[split]

    # Precompute Fiber-JEPA frozen forecasts (each row uses ONLY its own causal 64-step history!)
    prefix_past = outside.known(x_t[:prefix_end])
    # Collect all scored query origins & causal online history from lo..hi
    eval_origins = []
    eval_blocks = []
    for first, _, q in outside.groups(x_t, split):
        usable = q[outside.changes(x_t, q).isfinite().all((1, 2))]
        if len(usable):
            eval_origins.append(usable.numpy())
            eval_blocks.append(np.full(len(usable), first, dtype=np.int64))
    origins = np.concatenate(eval_origins)
    blocks = np.concatenate(eval_blocks)

    # All complete origins between prefix_end and hi - 8 for strictly causal online updates
    all_complete = outside.known(x_t).numpy()
    post_prefix = all_complete[
        (all_complete >= prefix_end) & (all_complete < hi - outside.HORIZONS[-1])
    ]
    # Union of origins that need Fiber forecasts
    need_t = np.unique(np.concatenate([prefix_past.numpy(), post_prefix, origins]))
    need_tensor = torch.from_numpy(need_t)
    f_delta, _ = outside.forecast(model, x_t, need_tensor, device)
    f_delta_np = f_delta.numpy().astype(np.float64)  # [M, 3, C]

    def lookup(idx_arr: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(need_t, idx_arr)
        ensure(np.array_equal(need_t[pos], idx_arr), "Forecast index lookup mismatch")
        return f_delta_np[pos]

    # Build prefix features & targets (all targets <= prefix_end)
    p_idx = prefix_past.numpy()
    p_fiber = lookup(p_idx)
    p_phi = build_features(x, p_idx, day, p_fiber)
    p_y = outside.changes(x_t, prefix_past).numpy().astype(np.float64).reshape(len(p_idx), -1)

    d_in = p_phi.shape[1]
    d_out = p_y.shape[1]

    # Initialize expanding & adaptive RLS experts from prefix (or zero-prefix for pure online!)
    # Also train a linear-only (no diurnal/fiber) baseline? Already in outside_report; here we have 4 experts:
    # 0: repeat (0 delta), 1: frozen_fiber, 2: rls_slow (global+online), 3: rls_fast (adaptive shrunk to slow)
    rls_slow = CausalRLS(d_in, d_out, ridge=cfg["ridge_slow"], forgetting=cfg["lam_slow"])
    rls_slow.update_batch(p_phi, p_y)

    rls_fast = CausalRLS(
        d_in, d_out, ridge=cfg["ridge_fast"], forgetting=cfg["lam_fast"], prior_weight=rls_slow.W
    )
    # Warm-start fast RLS on final 512 prefix pairs so it starts smooth at split boundary
    tail = min(512, len(p_idx))
    rls_fast.update_batch(p_phi[-tail:], p_y[-tail:])

    # Pure zero-prefix online RLS (starts from scratch with NO prefix fit!)
    rls_noprefix = CausalRLS(d_in, d_out, ridge=cfg["ridge_noprefix"], forgetting=cfg["lam_fast"])

    # Separate BayesianMixtureGuard per horizon (1, 4, 8) — exact-regret causal mixing!
    guards = [BayesianMixtureGuard(4, eta=cfg["eta"], share=cfg["share"]) for _ in outside.HORIZONS]
    guards_noprefix = [
        BayesianMixtureGuard(3, eta=cfg["eta"], share=cfg["share"]) for _ in outside.HORIZONS
    ]
    # Warm-start BayesianMixtureGuard weights strictly causally on the last 256 prefix pairs
    warm_n = min(256, len(p_idx))
    w_phi = p_phi[-warm_n:]
    w_fb = p_fiber[-warm_n:]
    w_y = p_y[-warm_n:].reshape(-1, len(outside.HORIZONS), c)
    w_slow = rls_slow.predict(w_phi).reshape(-1, len(outside.HORIZONS), c)
    w_fast = rls_fast.predict(w_phi).reshape(-1, len(outside.HORIZONS), c)
    w_zero = np.zeros_like(w_fb)
    for j in range(warm_n):
        for h_i in range(len(outside.HORIZONS)):
            guards[h_i].update(
                np.stack([w_zero[j, h_i], w_fb[j, h_i], w_slow[j, h_i], w_fast[j, h_i]]),
                w_y[j, h_i],
            )

    # Walk chronologically through blocks; update ONLY with pairs whose target t+8 <= block_start!
    # For test split, also absorb completed pairs from dev (prefix_end..lo) strictly before lo!
    stream_t = post_prefix[post_prefix + outside.HORIZONS[-1] <= hi]
    stream_fiber = lookup(stream_t)
    stream_phi = build_features(x, stream_t, day, stream_fiber)
    stream_y = (
        outside.changes(x_t, torch.from_numpy(stream_t))
        .numpy()
        .astype(np.float64)
        .reshape(len(stream_t), -1)
    )
    ptr = 0

    def advance_causally(clock_t: int):
        nonlocal ptr
        start_ptr = ptr
        while ptr < len(stream_t) and stream_t[ptr] + outside.HORIZONS[-1] <= clock_t:
            ptr += 1
        if ptr > start_ptr:
            # First update Bayesian mixture guards on newly arrived outcomes using predictions made BEFORE update
            sl = slice(start_ptr, ptr)
            ph = stream_phi[sl]
            yy = stream_y[sl].reshape(-1, len(outside.HORIZONS), c)
            fb = stream_fiber[sl]
            p_slow = rls_slow.predict(ph).reshape(-1, len(outside.HORIZONS), c)
            p_fast = rls_fast.predict(ph).reshape(-1, len(outside.HORIZONS), c)
            p_np = rls_noprefix.predict(ph).reshape(-1, len(outside.HORIZONS), c)
            zeros = np.zeros_like(fb)
            # Step-by-step causal guard update over arrived pairs
            for j in range(len(ph)):
                for h_i in range(len(outside.HORIZONS)):
                    exp4 = np.stack([zeros[j, h_i], fb[j, h_i], p_slow[j, h_i], p_fast[j, h_i]])
                    guards[h_i].update(exp4, yy[j, h_i])
                    exp3 = np.stack([zeros[j, h_i], fb[j, h_i], p_np[j, h_i]])
                    guards_noprefix[h_i].update(exp3, yy[j, h_i])
            # Now causally update RLS parameters with the newly completed outcomes
            rls_slow.update_batch(ph, stream_y[sl])
            rls_fast.set_prior(rls_slow.W)
            rls_fast.update_batch(ph, stream_y[sl])
            rls_noprefix.update_batch(ph, stream_y[sl])

    # Evaluate block by block (identical causal block clock to outside.py!)
    q_fiber = lookup(origins)
    q_phi = build_features(x, origins, day, q_fiber)
    q_true = outside.changes(x_t, torch.from_numpy(origins)).numpy().astype(np.float64)  # [N, 3, C]

    sq = {
        k: np.empty((len(origins), len(outside.HORIZONS)), dtype=np.float64)
        for k in ("repeat", "frozen", "rls_slow", "rls_fast", "online_guard", "zero_prefix_guard")
    }
    unique_blocks, b_starts = np.unique(blocks, return_index=True)
    b_ends = np.append(b_starts[1:], len(origins))
    for blk_t, i0, i1 in zip(unique_blocks, b_starts, b_ends, strict=True):
        # Strictly causal: unlock ONLY observations with t + 8 <= blk_t!
        advance_causally(int(blk_t))
        ph = q_phi[i0:i1]
        fb = q_fiber[i0:i1]
        yy = q_true[i0:i1]
        zeros = np.zeros_like(fb)
        p_slow = rls_slow.predict(ph).reshape(-1, len(outside.HORIZONS), c)
        p_fast = rls_fast.predict(ph).reshape(-1, len(outside.HORIZONS), c)
        p_np = rls_noprefix.predict(ph).reshape(-1, len(outside.HORIZONS), c)
        p_guard = np.empty_like(fb)
        p_zguard = np.empty_like(fb)
        for h_i in range(len(outside.HORIZONS)):
            p_guard[:, h_i] = guards[h_i].mix(
                np.stack([zeros[:, h_i], fb[:, h_i], p_slow[:, h_i], p_fast[:, h_i]])
            )
            p_zguard[:, h_i] = guards_noprefix[h_i].mix(
                np.stack([zeros[:, h_i], fb[:, h_i], p_np[:, h_i]])
            )
        for k, pred in (
            ("repeat", zeros),
            ("frozen", fb),
            ("rls_slow", p_slow),
            ("rls_fast", p_fast),
            ("online_guard", p_guard),
            ("zero_prefix_guard", p_zguard),
        ):
            sq[k][i0:i1] = np.mean((pred - yy) ** 2, axis=-1)

    # Verify exact origin match against registered adaptive11_s0 ledger!
    ref = audit.arrays(outside.FOLDER / "adaptive11_s0" / split / f"{name}.npz")
    ensure(np.array_equal(origins.astype(np.int32), ref["origin"]), f"Origin mismatch on {name}")
    # Also pull baseline methods from registered ledger for exact paired comparison
    for m_idx, m_name in enumerate(outside.METHODS):
        if m_name in ("prefix", "prefix_numeric", "prefix_joint", "recent", "joint"):
            sq[m_name] = ref["squared"][:, :, m_idx].astype(np.float64)

    return origins, sq, [g.weights.round(3).tolist() for g in guards]


def block_bootstrap_diff(
    origins_by_station: list[np.ndarray],
    sq_a: list[np.ndarray],
    sq_b: list[np.ndarray],
    lo: int,
    week_steps: int,
    *,
    draws: int = 20000,
    seed: int = 2971,
):
    """Exact 7-day calendar-block paired bootstrap matching outside_report.py."""
    # Map each station's origins to 7-day block index starting at split boundary lo
    n_st = len(origins_by_station)
    max_blk = max(int((o[-1] - lo) // week_steps) for o in origins_by_station) + 1
    # Per-station per-block sum of squared errors and counts
    sa = np.zeros((n_st, max_blk), dtype=np.float64)
    sb = np.zeros((n_st, max_blk), dtype=np.float64)
    cnt = np.zeros((n_st, max_blk), dtype=np.float64)
    for s_i, (o, a, b) in enumerate(zip(origins_by_station, sq_a, sq_b, strict=True)):
        blk = (o - lo) // week_steps
        np.add.at(sa[s_i], blk, a)
        np.add.at(sb[s_i], blk, b)
        np.add.at(cnt[s_i], blk, 1.0)
    point = float(
        np.mean([np.sqrt(a.mean()) - np.sqrt(b.mean()) for a, b in zip(sq_a, sq_b, strict=True)])
    )
    rng = np.random.default_rng(seed)
    w = rng.multinomial(max_blk, np.full(max_blk, 1.0 / max_blk), size=draws)  # [D, B]
    # [D, S]
    den = np.maximum(w @ cnt.T, 1.0)
    ra = np.sqrt((w @ sa.T) / den)
    rb = np.sqrt((w @ sb.T) / den)
    diff = (ra - rb).mean(axis=1)
    ci = np.quantile(diff, [0.025, 0.975]).tolist()
    return dict(diff=round(point, 5), ci95=[round(c, 5) for c in ci])


def run(a):
    device = torch.device(a.device)
    bundle = load_checkpoint(a.model, device=device)
    index = audit.record(outside_data.INDEX)
    cfg = dict(
        ridge_slow=a.ridge_slow,
        lam_slow=a.lam_slow,
        ridge_fast=a.ridge_fast,
        lam_fast=a.lam_fast,
        ridge_noprefix=a.ridge_noprefix,
        eta=a.eta,
        share=a.share,
    )
    collections = {
        "house": ["house"],
        "power": ["power"],
        "air": sorted(k for k in index if k.startswith("air_")),
    }
    summary = dict(model=a.model.stem, split=a.split, config=cfg, collections={})
    for col, names in collections.items():
        day = 24 * 60 // outside_data.INTERVAL[col]
        week = 7 * day
        per_st = {}
        origins_list = []
        weights_sample = None
        for name in names:
            o, sq, gw = run_series(bundle.model, name, a.split, day, device, cfg=cfg)
            origins_list.append(o)
            weights_sample = gw
            for m, arr in sq.items():
                per_st.setdefault(m, []).append(arr)
        lo = outside_data.bounds(index[names[0]]["shape"][0])[a.split][0]
        # Average RMSE across stations per horizon (matching outside_report.py)
        rmse = {}
        for m, lst in per_st.items():
            rmse[m] = {
                f"h{h}": round(float(np.mean([np.sqrt(x[:, hi].mean()) for x in lst])), 4)
                for hi, h in enumerate(outside.HORIZONS)
            }
        # Paired 7-day block bootstrap at h=8 vs prefix_numeric, prefix, frozen, recent
        h8 = 2
        paired = {}
        for base in ("frozen", "prefix", "prefix_numeric", "recent"):
            paired[f"online_guard_minus_{base}_h8"] = block_bootstrap_diff(
                origins_list,
                [x[:, h8] for x in per_st["online_guard"]],
                [x[:, h8] for x in per_st[base]],
                lo,
                week,
            )
        paired["zero_prefix_guard_minus_frozen_h8"] = block_bootstrap_diff(
            origins_list,
            [x[:, h8] for x in per_st["zero_prefix_guard"]],
            [x[:, h8] for x in per_st["frozen"]],
            lo,
            week,
        )
        paired["zero_prefix_guard_minus_recent_h8"] = block_bootstrap_diff(
            origins_list,
            [x[:, h8] for x in per_st["zero_prefix_guard"]],
            [x[:, h8] for x in per_st["recent"]],
            lo,
            week,
        )
        summary["collections"][col] = dict(
            rmse=rmse, paired_h8=paired, final_expert_weights=weights_sample
        )
        print(
            col,
            "h8 RMSE:",
            {k: v["h8"] for k, v in rmse.items()},
            "vs prefix_numeric:",
            paired["online_guard_minus_prefix_numeric_h8"],
            flush=True,
        )

    out = a.out or (Path("benchmarks/multimodal/scores/outside") / f"online_guard_{a.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "model", type=Path, default=Path("models/multimodal/adaptive11_s0.pt"), nargs="?"
    )
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--device", default="cpu")
    p.add_argument("--ridge-slow", type=float, default=25.0)
    p.add_argument("--lam-slow", type=float, default=0.99985)
    p.add_argument("--ridge-fast", type=float, default=120.0)
    p.add_argument("--lam-fast", type=float, default=0.9985)
    p.add_argument("--ridge-noprefix", type=float, default=40.0)
    p.add_argument("--eta", type=float, default=1.0)
    p.add_argument("--share", type=float, default=0.002)
    p.add_argument("--out", type=Path)
    run(p.parse_args())
