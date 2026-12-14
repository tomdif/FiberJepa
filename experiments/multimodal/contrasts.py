"""Matched differences across frozen models and controlled changes to their inputs.

Resample the same experimental units on the two sides of a comparison.
Recompute the nonlinear metric on each paired bootstrap draw.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from . import audit, evidence, protocol, scores, speech_control
from .robot_data import ensure

DRAWS = 20000
SEED = 182904


@dataclass(frozen=True)
class Pair:
    first: np.ndarray
    second: np.ndarray
    root: bool = False
    scale: float = 1.0


def paired(
    comparisons: Mapping[str, Pair],
    unit,
    *,
    equal=False,
    strata=None,
    seed=SEED,
    draws=DRAWS,
):
    """Compare multiple metrics with a shared partition of rows.

    Average the two sides within a bootstrap sample before taking a square
    root. 'equal' is for people or episodes with unequal numbers of windows.
    A stratum, if present, is constant within a whole resampling unit.
    """
    labels, group = np.unique(unit, return_inverse=True)
    n, total = len(labels), len(group)
    ensure(n > 0 and total > 0 and draws > 1 and len(comparisons), "Empty comparison")
    size = np.bincount(group).astype(np.float64)
    specs = list(comparisons.values())
    x = np.empty((n, 2, len(specs)), np.float64)
    for j, c in enumerate(specs):
        for i, v in enumerate((c.first, c.second)):
            v = np.asarray(v, dtype=np.float64)
            ensure(v.shape == (total,) and np.isfinite(v).all(), "Invalid vector")
            ensure(not c.root or np.all(v >= 0), "Negative squared error")
            x[:, i, j] = np.bincount(group, weights=v)
    if equal:
        x /= size[:, None, None]
        size = np.ones_like(size)
    roots = np.array([c.root for c in specs])
    factors = np.array([c.scale for c in specs])

    def delta(values):
        values[..., roots] = np.sqrt(values[..., roots])
        return (values[..., 0, :] - values[..., 1, :]) * factors

    observed = delta(x.sum(axis=0) / size.sum())
    if strata is not None:
        levels = np.asarray(strata)
        ensure(levels.shape == (total,), "Wrong number of strata")
        by_unit = levels[np.unique(unit, return_index=True)[1]]
        ensure(np.array_equal(by_unit[group], levels), "Mixed group")
        sets = [np.flatnonzero(by_unit == t) for t in np.unique(by_unit)]
    else:
        sets = [np.arange(n)]
    rng = np.random.default_rng(seed)
    trials = np.empty((draws, len(specs)))
    step = max(1, min(2000, 250000 // n))
    for start in range(0, draws, step):
        k = min(draws - start, step)
        if strata is None:
            sample = rng.integers(n, size=(k, n))
        else:
            sample = np.concatenate([rng.choice(part, size=(k, len(part))) for part in sets], 1)
        index = sample + n * np.arange(k)[:, None]
        weights = np.bincount(index.ravel(), minlength=n * k).reshape(k, n).astype(float)
        values = (weights @ x.reshape(n, -1)).reshape(k, 2, -1)
        trials[start : start + k] = delta(values / (weights @ size)[:, None, None])
    bounds = np.quantile(trials, (0.025, 0.975), axis=0)
    sign = x[:, 0] - x[:, 1]
    return {
        name: dict(
            n=total,
            units=n,
            equal=equal,
            strata=len(sets),
            difference=float(observed[j]),
            ci95=bounds[:, j].tolist(),
            higher=int((sign[:, j] > 0).sum()),
            lower=int((sign[:, j] < 0).sum()),
            ties=int((sign[:, j] == 0).sum()),
        )
        for j, name in enumerate(comparisons)
    }


def wearable(first, second=None, *, draws=DRAWS):
    """One vote per participant. The linear classifier differs from the autoregression."""
    result = {}
    if second is not None:
        evidence.exact(first, second, ("row", "cluster", "participant", "label"))
        refs = {"other": (second, "model", "model")}
    else:
        refs = {
            "linear": (first, "feature", "ar"),
            "acceleration": (first, "accel", "accel"),
            "gyroscope": (first, "gyro", "gyro"),
            "hold": (first, None, "persist"),
            "velocity": (first, None, "velocity"),
        }
    y = first["label"]
    for tag, (source, label, motion) in refs.items():
        if label is not None:
            result["activity_pp_vs_" + tag] = Pair(
                first["model_prediction"] == y, source[label + "_prediction"] == y, scale=100
            )
        for i, h in enumerate((1, 4, 8)):
            result[f"rmse_h{h}_vs_" + tag] = Pair(
                first["model_error"][:, i], source[motion + "_error"][:, i], root=True
            )
    return paired(result, first["participant"], equal=True, draws=draws)


def microphones(d1, d2, *, draws=DRAWS):
    evidence.exact(d1, d2, ("row", "cluster", "step", "exchange", "rotate"))
    return paired(
        dict(episode_cm=Pair(d1["full"], d2["full"])),
        d1["cluster"],
        equal=True,
        strata=d1["cluster"] // 1000,
        draws=draws,
    )


def physical(source, d, other, *, draws=DRAWS):
    """Compare full models and one or more controls on the exact same origin rows."""
    comparisons = {}
    if other is not None:
        evidence.exact(d, other)
        conditions = [("other", other, "all")]
    else:
        conditions = [
            (k, d, k)
            for k in (
                "persist",
                "linear",
                "net",
                "passive",
                "blindforce",
                "silent",
                "sensors",
                "vision",
                "shuffled",
            )
            if k + "_state" in d
        ]
    for tag, x, key in conditions:
        for suffix in ("state", "touch", "cm", "cart"):
            target = key + "_" + suffix
            if target not in x:
                continue
            u, v = d["all_" + suffix], x[target]
            if suffix == "cart":
                u, v = u.astype(float) ** 2, v.astype(float) ** 2
            if u.ndim == 2:
                u, v = u[:, -1], v[:, -1]
            comparisons[suffix + "_vs_" + tag] = Pair(u, v, root=suffix != "cm")
        if source == "shear" and key + "_position" in x:
            evidence.exact(d, x, ("cart_truth",))
            comparisons["order_pp_vs_" + tag] = Pair(
                np.repeat(evidence.order(d), 2), np.repeat(evidence.order(x, key), 2), scale=100
            )
    if source in ("speech", "libero"):
        if other is not None:
            evidence.exact(d, other, ("label",))
            for name in ("rank", "open_rank"):
                if name in d:
                    comparisons[name + "_pp_vs_other"] = Pair(
                        d[name] == 1, other[name] == 1, scale=100
                    )
        else:
            k = "direct_rank" if source == "speech" else "camera_rank"
            comparisons["rank_pp_vs_" + k] = Pair(d["rank"] == 1, d[k] == 1, scale=100)
    return paired(comparisons, d["cluster"], draws=draws)


def specialist(source, part, d, *, draws=DRAWS):
    _, ctrl = audit.specialist(source, part)
    evidence.exact(d, ctrl)
    c = {}
    for k in ("state", "touch", "cm", "cart"):
        if "linear_" + k not in ctrl:
            continue
        a, b = d["all_" + k], ctrl["linear_" + k]
        if k == "cart":
            a, b = a.astype(float) ** 2, b.astype(float) ** 2
        if a.ndim == 2:
            a, b = a[:, -1], b[:, -1]
        c[k + "_vs_ridge"] = Pair(a, b, root=k != "cm")
    if source == "cria":
        _, p = scores.numeric_controls(part)
        evidence.exact(d, p)
        for k in ("state", "touch", "cm"):
            a, b = d["passive_" + k], p["passive_" + k]
            if a.ndim == 2:
                a, b = a[:, -1], b[:, -1]
            c[k + "_passive_vs_ridge"] = Pair(a, b, root=k != "cm")
        for k in ("setpoint", "last_command"):
            c["cm_vs_" + k] = Pair(d["all_cm"], p[k + "_cm"])
    return paired(c, d["cluster"], draws=draws)


def voices(split, first, other=None):
    """Room differences with speaker sensitivity, retaining halves of a matched layout together."""
    keep = protocol.designs()[split]["first_new_start"]
    targets = (
        {"other": (other, "voice")}
        if other is not None
        else {k: (first, k) for k in speech_control.METHODS if k != "voice"}
    )

    def filtered(d):
        return {k: v[keep] for k, v in d.items()}

    return {
        tag: dict(
            all_groups=evidence.compare_voice(first, data, method),
            unique_start=evidence.compare_voice(filtered(first), filtered(data), method),
        )
        for tag, (data, method) in targets.items()
    }


def compare(a, b=None, *, draws=DRAWS):
    """Pass a (model name, audited score sheet) and optionally a matched comparison."""
    name, main = a
    if b is not None:
        alt, ref = b

    def get(kind, part, n, spec):
        return audit.intervention(kind, n, part, spec["model"])[1]

    out = {}
    for source, item in main["panel"].items():
        if source == "wisdm":
            continue  # matched on the CPU, grouped by person not by device trial
        split = item["predictions"]["split"]
        data = audit.panel(name, source, split, main["model"])[1]
        other = audit.panel(alt, source, split, ref["model"])[1] if b else None
        out[source] = physical(source, data, other, draws=draws)
        if not b and source != "speech":
            out[source].update(specialist(source, split, data, draws=draws))
    if "voice" in main:
        part = main["voice"]["split"]
        for k, fn in [("voice", voices), ("synchrony", microphones)]:
            data = get(k, part, name, main)
            other = get(k, part, alt, ref) if b else None
            if k == "voice":
                out[k] = fn(part, data, other)
            elif b:
                out[k] = fn(data, other, draws=draws)
    if "phone" in main:
        p = main["phone"]
        x = evidence.wearable(name, p["split"], p["trained_on_phone"])[1]
        y = evidence.wearable(alt, p["split"], ref["phone"]["trained_on_phone"])[1] if b else None
        out["phone"] = wearable(x, y, draws=draws)
    return out
