"""Replan from the last five images and four blocks of commands.

The controller receives no labels, states, native rewards or demonstration.
Every embodiment uses the same tree of commands, active-axis mask, objective,
and decision on recent forecast residuals.
"""

import numpy as np
import torch
from torch.nn import functional as F

K = 32
H = 4
AXES = 8


def paths(seed, n=1):
    # Independent smooth trajectories. No data or environment access.
    rng = np.random.default_rng(seed)
    knots = rng.uniform(-1, 1, (n, 3, AXES)).astype(np.float32)
    w = np.linspace(0, 1, 8, endpoint=False, dtype=np.float32)[None, :, None]
    raw = np.concatenate([(1 - w) * knots[:, j : j + 1] + w * knots[:, j + 1 : j + 2] for j in range(2)], 1)
    return raw.reshape(n, 4, 4, AXES)


def pool(seed, last, axes):
    rng = paths(seed, 14)
    hold = np.broadcast_to(last[-1], (1, 4, 4, 8))
    repeat = np.broadcast_to(last, (1, 4, 4, 8))
    full = np.concatenate([rng, -rng, hold, repeat, -repeat, np.zeros_like(hold)], 0)
    full[:, :, :, axes:] = 0.0
    assert full.shape == (K, 4, 4, 8)
    return full


def decide(ref, alt, copy):
    assert ref.shape == alt.shape == copy.shape == (4,)
    return (ref.sum() > copy.sum()) & (alt < ref).all()


def forecast(net, alt, z, v, u, mask):
    if alt is None:
        a, b = net.world.step_twin(z, v, u, mask)
        return F.layer_norm(0.5 * (a + b), (256,))
    return alt(z, v, u, mask)


def predict(net, head, z, goal, actions, menu, mask):
    assert z.shape == (5, 256, 256) and goal.shape == (1, 256, 256) and actions.shape == (4, 4, 8)
    n, h = menu.shape[:2]
    assert n == K and 0 < h <= H
    old = z[:4]
    copy = old.sub(z[1:]).square().mean((-2, -1))

    def history(which):
        y = forecast(net, which, old, torch.zeros_like(old), actions, mask.expand(4, -1))
        return y.float().sub(z[1:]).square().mean((-2, -1))

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
        ref = history(None)
        test = history(head) if head is not None else ref
        changed = bool(decide(ref, test, copy))
        src = head if changed else None
        cur = z[-1:].expand(n, -1, -1)
        vel = cur - z[-2:-1]
        for cmd in menu.unbind(1):
            y = forecast(net, src, cur, vel, cmd, mask.expand(n, -1))
            vel, cur = y - cur, y
    cost = (cur.float() - goal).square().mean((-1, -2))
    return int(cost.argmin()), dict(
        changed=changed,
        reference=ref.tolist(),
        alternative=test.tolist(),
        copy=copy.tolist(),
        cost=cost.tolist(),
    )
