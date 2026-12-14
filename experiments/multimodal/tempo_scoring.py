"""Pair speed with a separately demonstrated style, leaving the goal unchanged."""

from __future__ import annotations

import numpy as np

from fiberjepa import request, tempo

from ..packing import protocol as p
from . import tempo_capture as data


def landmarks(xyz):
    return tempo.Directions(tempo.moments(xyz).mean(0))


def motions(tape):
    """Fixed 28-interval observation including settling. Positions in millimetres."""
    x = tape["arm"][:, data.WARM :, 12:15] * 100 + np.array([425.0, 0.0, 0.0])
    v = np.diff(x, axis=1)
    w = np.linalg.norm(v, axis=2)
    at_rest = v[:, :1] * 0
    a = np.diff(v, axis=1, prepend=at_rest, append=at_rest)
    return dict(
        endpoint=np.linalg.norm(x[:, -1] - 1000 * tape["route"][1], axis=1),
        distance=w.sum(-1),
        midpoint=tempo.clock(x)[:, 0],
        peak=w.max(-1),
        rms=np.sqrt(np.square(a).sum(-1).mean(-1)),
        start=np.linalg.norm(x[:, 0] - 1000 * tape["route"][0], axis=1),
    )


def compose(frame, source, example):
    """Analogical addition. The origin is the mean plain demonstration at normal pace."""
    return np.asarray(source) + np.asarray(example) - frame.proposals[2]


def episode(frame, logits, demonstrations, endpoint, *, rule="sum"):
    """Return one score for each family and each independent pair of arm starts.

    Each family has four frames of speech or writing and all seven requests.
    The source is always an ordinary slow or fast request. The donor is an
    unlabeled recording at normal pace, sometimes with smoothing. Code 6
    is a refusal. All computations precede reading any endpoint errors.
    """
    p.check(logits.ndim == 3 and logits.shape[1:] == (672, 7), "Need 24 matched families")
    p.check(demonstrations.shape == (128, 6, 2) and endpoint.shape == (128, 6), "Unmatched motions")
    values = logits.reshape(len(logits), 24, 4, 7, 7)
    codes = np.array([0, 1, 4, 5])
    idx = codes if rule == "direct" else np.array([0, 0, 4, 4])
    base, decline = request.interpret(values[:, :, :, idx], frame)
    # [arm, rendering, family, frame, target, coordinate]
    use = [3, 2, 3, 2] if rule == "reverse" else [2, 3, 2, 3]
    delta = demonstrations[:, None, None, None, use, :]
    if rule in ("plain", "direct"):
        delta = np.broadcast_to(frame.proposals[2], delta.shape)
    elif rule == "specified":
        delta = np.broadcast_to(frame.proposals[use], delta.shape)
    elif rule not in ("sum", "reverse", "fields"):
        raise ValueError("Unknown composition rule")
    xy = compose(frame, base[None], delta)
    if rule == "fields":
        xy[..., 0] = base[None, ..., 0]
        xy[..., 1] = delta[..., 1]
    chosen = np.where(decline[None], 6, frame.choice(xy))
    exact = chosen == codes
    ok = endpoint[:, None, None, None, codes] <= 5.0
    return {
        "solved": (exact & ok).mean((1, 3, 4)),
        "exact": exact.mean((1, 3, 4)),
        "plain": (exact & ok)[..., ::2].mean((1, 3, 4)),
        "smooth": (exact & ok)[..., 1::2].mean((1, 3, 4)),
        "declined": (chosen == 6).mean((1, 3, 4)),
    }


def interval(x, *, seed=761403, draws=20000):
    """Bootstrap sampled scene pairs and language families as two crossed factors."""
    x = np.asarray(x, dtype=np.float64)
    p.check(x.ndim in (1, 2) and np.isfinite(x).all(), "Bootstrap shape")
    gen = np.random.default_rng(seed)

    def weights(n):
        return gen.multinomial(n, np.full(n, 1 / n), size=draws) / n

    u = weights(len(x)) @ x
    if x.ndim == 2:
        u = (u * weights(x.shape[1])).sum(1)
    return dict(
        points=round(float(100 * x.mean()), 6),
        ci95=np.round(np.quantile(u, [0.025, 0.975]) * 100, 6).tolist(),
    )
