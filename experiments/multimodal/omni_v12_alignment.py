"""Infer an actuator basis by comparing observed motion to frozen model predictions.

Inputs are ordered current/following RGB pairs and actual control blocks.
No labels, simulator variables, axes with prescribed meaning, or domain routing.
"""

import torch
from torch.nn import functional as F


def queries(axes, device, amount=0.65):
    basis = F.pad(torch.eye(axes, device=device), (0, 8 - axes))
    return (torch.cat([basis, -basis], 0) * amount)[:, None, :].expand(-1, 4, -1)


def interpret(pred, observed):
    """Two estimates of motion coordinates in the model's actuator space."""
    n, k, r, d = pred.shape
    plus, minus = pred.float().chunk(2, 1)
    q = observed[:, None].float()
    loss = (pred - q).square().mean((-2, -1))
    mid = (plus + minus) * 0.5
    directions = (plus - minus) * 0.5
    residual = q - mid.mean(1, keepdim=True)
    v = directions.flatten(2)
    gram = v @ v.transpose(1, 2) / (r * d)
    rhs = v @ residual.flatten(2).transpose(1, 2) / (r * d)
    ridge = 0.075 * gram.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1.0e-5)
    eye = torch.eye(k // 2, device=pred.device)
    response = torch.linalg.solve(gram + ridge[:, None, None] * eye, rhs).squeeze(-1)
    return loss, response, gram.diagonal(dim1=1, dim2=2)


def analyze(net, ssl, before, after, axes):
    n = len(before)
    with torch.inference_mode():
        z, q = net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.cat([before, after]))[1]).chunk(
            2, 0
        )
        bank = queries(axes, z.device)
        repeat = z.repeat_interleave(2 * axes, 0)
        mask = torch.arange(8, device=z.device)[None, :].lt(axes).float().expand(len(repeat), -1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            a, b = net.world.step_twin(repeat, torch.zeros_like(repeat), bank.repeat(n, 1, 1), mask)
        pred = F.layer_norm(0.5 * (a + b), (z.shape[-1],)).float().reshape(n, 2 * axes, *z.shape[1:])
        return interpret(pred, q)


def nearest_signed(mat):
    from scipy.optimize import linear_sum_assignment

    idx, j = linear_sum_assignment(-mat.abs().cpu().numpy())
    out = torch.zeros_like(mat)
    out[idx, j] = torch.where(mat[idx, j] < 0, -1.0, 1.0).to(mat)
    return out


def polar(mat):
    u, _, v = torch.linalg.svd(mat)
    return u @ v


def fit(observed, loss, coeff):
    """Select a single near-orthogonal mapping. Use identity under ambiguous evidence.

    The two halves interleave disjoint pairs of complete signed sweeps.
    The auxiliary controls use the identical input set.
    """
    n, d = observed.shape
    assert n % (2 * d) == 0 and n >= 4 * d and coeff.shape == observed.shape
    I = torch.eye(d, dtype=observed.dtype)
    x = F.normalize(observed, dim=1)
    a, b = loss.chunk(2, 1)
    delta = F.normalize(b - a, dim=1)
    y = F.normalize(coeff, dim=1)
    signal = 0.5 * (y + delta)

    def cross(u, v):
        return u.T @ v * d / len(u)

    cov = cross(x, signal)
    rot = polar(cov)
    signed = nearest_signed(cov)
    first = nearest_signed(cross(x[: n // 2], signal[: n // 2]))
    last = nearest_signed(cross(x[n // 2 :], signal[n // 2 :]))
    gap = (rot * cov).sum() - (signed * cov).sum()
    tentative = rot if gap > 0.1 * cov.abs().amax(1).sum() else signed
    alt = []
    for i in [0, n // 2]:
        sl = slice(i, i + n // 2)
        v = x[sl]
        z = signal[sl]
        alt.append(float(((v @ tentative - v) * z).sum(1).mean()))
    gate = min(alt) > 0.10 and (torch.equal(first, last) or gap > 0.1 * cov.abs().amax(1).sum())
    return dict(
        identity=I,
        raw=nearest_signed(cross(x, delta)),
        signed=signed,
        rotation=rot,
        guard=tentative if gate else I,
    ), dict(
        cov=cov.tolist(),
        gains=alt,
        discrete_agree=torch.equal(first, last),
        decision=bool(gate),
        gap=float(gap),
    )
