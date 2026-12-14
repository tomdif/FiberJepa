"""Recover actual squared distances and analogies from within-scene inner products."""

from __future__ import annotations

import numpy as np

I = np.eye(4)
PAIR = np.array([[1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]])
COMPLETE = np.ones((3, 4, 4)) - I - 2 * I[PAIR]
# Coefficients of the missing observation vanish even before multiplication.
SIGNS = np.array([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])
AXES = np.array([[1, -1, 0, 0], [0, 0, 1, -1]])


def dot(a, g, b):
    return (a @ g) @ b.swapaxes(-1, -2)


def diag(a):
    return a.diagonal(axis1=-2, axis2=-1)


def distance(a, g, b):
    value = diag(dot(a, g, a))[..., None] + diag(dot(b, g, b))[..., None, :] - 2 * dot(a, g, b)
    if not np.isfinite(value).all() or value.min() < -1.0e-9:
        raise ValueError("Invalid distance")
    return np.maximum(value, 0)


def weights(names, sizes, order):
    """A common ordering is used for the geometry check only. Keep paths shuffled for actions."""
    out = {}
    rows = np.eye(sum(sizes))
    start = 0
    for k, n in zip(names, sizes, strict=True):
        v = rows[start : start + n]
        start += n
        if n == 8:
            out[k + "_all"] = v
            # Each row of order maps an unsorted candidate to its true direction.
            out[k] = (I[order].transpose(0, 2, 1) @ v)[:, None] * 0.5
        else:
            out[k] = v
    return out


def ranks(a, g, b):
    return distance(a, g, b).argmin(-1)


def transfer(a, g, b):
    return {
        k: ranks(w @ a, g, b)
        for k, w in zip(
            ("direct", "completion", "wrong1", "wrong2", "opposite"),
            [I, *COMPLETE, I[PAIR[0]]],
            strict=True,
        )
    }


def shape(v, g):
    small = dot(v, g, v)
    axes = dot(AXES, small, AXES)
    scale = diag(axes).mean(-1)
    if scale.min() < 1e-20:
        raise ValueError("Collapsed forecast")
    closure = np.sqrt(np.maximum(0, diag(dot(SIGNS, small, SIGNS))) / scale[..., None])
    length = np.sqrt(np.maximum(0, diag(axes)))
    norm = length.prod(-1)
    return dict(
        closure=closure,
        angle_cosine=axes[..., 0, 1] / np.maximum(norm, 1e-16),
        ratio=length.min(-1) / np.maximum(length.max(-1), 1e-16),
        rms=np.sqrt(scale),
        distances=distance(I, small, I),
    )


def retrieve(world, q, g, motor, dot_product=False):
    # Restrict the goal queries after prediction. Labels and target coordinates never
    # select any program. As in speech_control, lower program index wins a tie.
    scores = dot(q, g, motor) if dot_product else -distance(q, g, motor)
    choice = np.take_along_axis(scores.argmax(-1), world["label"][:, None, :], axis=-1)
    hit = np.take_along_axis(world["hit"], choice[..., None], axis=-1)[..., 0]
    return choice, hit


def action(world, z, g):
    out = {}
    for k in ("speech", "text", "blind_speech"):
        for how, w in (("direct", I), ("completion", COMPLETE[0]), ("opposite", I[PAIR[0]])):
            out[k + "_" + how] = retrieve(world, w @ z[k], g, z["motor_all"])
    out["synthetic"] = retrieve(world, z["synthetic"], g, z["motor_all"])
    for name, q in (
        ("dot", z["speech"]),
        ("dot_opposite", z["speech"][PAIR[0]]),
        ("dot_completed_cue", z["synthetic"]),
        ("dot_completed_effect", COMPLETE[0] @ z["speech"]),
    ):
        out[name] = retrieve(world, q, g, z["motor_all"], True)
    return out
