"""Balanced simultaneous actuator identification without a domain label.

For any number of controls, take nonconstant columns of the smallest binary
Hadamard design with enough room. Each column is excited on every block, all
columns are orthogonal, and a constant observation offset cancels in the fit.
"""

import torch
from torch.nn import functional as F

from . import omni_v12_alignment as basis


def design(d):
    if d < 1 or d > 8:
        raise ValueError("Unsupported interface")
    a = torch.ones(1, 1)
    while len(a) <= d:
        a = torch.cat([torch.cat([a, a], 1), torch.cat([a, -a], 1)], 0)
    return a[:, 1 : d + 1] * 0.55


def infer(commands, errors, forward, inverse):
    """Project independent signed forward/inverse evidence onto action coordinates."""
    n, d = commands.shape
    assert torch.equal(commands, design(d)) and errors.shape == (n, 2 * d)
    assert forward.shape == inverse.shape == commands.shape
    left, right = errors.chunk(2, dim=1)
    f = 0.5 * F.normalize(forward, dim=1) + 0.5 * F.normalize(right - left, dim=1)
    g = F.normalize(inverse, dim=1)
    x = F.normalize(commands, dim=1)
    s = (f + g) * 0.5
    c = x.T @ s * d / n
    I = torch.eye(d)
    perm = basis.nearest_signed(c)
    polar = basis.polar(c + 0.025 * I)
    gain = ((polar - perm) * c).sum() / c.abs().amax(1).sum().clamp_min(1.0e-5)
    candidate = polar if gain > 0.08 else perm

    def test(mat):
        return torch.stack([(x @ mat * y).sum(1).mean() for y in (f, g)])

    support = test(candidate)
    delta = support - test(I)
    # Both estimates must agree on at least half the direction on average,
    # and must prefer the inferred map to the unmodified convention.
    credible = bool(support.min() > 0.5 and delta.min() > 0.05 and delta.mean() > 0.18)
    return dict(
        identity=I, signed=perm, continuous=polar, estimate=candidate, guard=candidate if credible else I
    ), dict(support=support.tolist(), delta=delta.tolist(), trusted=credible, gap=float(gain))
