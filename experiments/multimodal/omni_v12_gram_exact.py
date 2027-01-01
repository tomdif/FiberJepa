"""Compute signed-permutation-invariant features without dependence on reduction order."""

import torch

from . import omni_v12_gram_jepa as original


def canonical(u, q, mask, mode):
    if mode == "coordinates":
        return original.pairs(u, q, mask, mode)
    assert mode in ("products", "joint")
    b, n = q.shape[:2]
    past = u.float() * mask[:, None, None, :]
    options = q.float() * mask[:, None, None, :]
    left = options[:, :, None].expand(-1, -1, 4, -1, -1)
    right = past[:, None].expand(-1, n, -1, -1, -1)

    def dot(a, b):
        values = (a.unsqueeze(-2) * b.unsqueeze(-3)).sort(-1).values
        return values.sum(-1).flatten(-2)

    fixed = torch.cat([dot(a, c) for a, c in ((left, left), (right, right), (left, right))], -1)
    coords = (
        torch.asinh(5.0 * torch.cat((left.flatten(-2), right.flatten(-2)), -1))
        if mode == "joint"
        else u.new_zeros(b, n, 4, 64, dtype=torch.float32)
    )
    return torch.cat((coords, torch.asinh(5.0 * fixed), mask[:, None, None].float().expand(-1, n, 4, -1)), -1)
