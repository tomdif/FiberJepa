"""Relative motion in a frozen patch representation.

When controls and image motion use unknown coordinate frames, compare
distances to a small set of observed interventions rather than fitting
the unobserved degrees of freedom. All scales come from earlier records.
"""

import torch

from . import omni_v12_flux as movement


def moments(velocity, mass):
    # The spatial mean, circulation and expansion describe rigid motion.
    # Use the center of the varying features instead of a fixed image origin.
    n, h, w, d = velocity.shape
    assert d == 2 and mass.shape == (n, h, w, 1)
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, h, device=velocity.device),
        torch.linspace(-1, 1, w, device=velocity.device),
        indexing="ij",
    )
    grid = torch.stack([x, y], -1)
    prob = mass / mass.sum((1, 2), keepdim=True).clamp_min(1.0e-7)
    mean = lambda z: (z * prob).sum((1, 2))
    xy = grid - mean(grid)[:, None, None]
    divergence = (xy * velocity).sum(-1, keepdim=True)
    rotation = (xy[..., 0] * velocity[..., 1] - xy[..., 1] * velocity[..., 0])[..., None]
    speed = velocity.square().sum(-1, keepdim=True).sqrt()
    return torch.cat([mean(velocity), mean(rotation), mean(divergence), mean(speed)], -1)


def tangent(z):
    # Solve the two spatial normal equations separately in each patch.
    a = z.float().unflatten(-2, (16, 16))
    middle = 0.5 * (a[1:] + a[:-1])
    dx = 0.5 * (middle[:, 1:-1, 2:] - middle[:, 1:-1, :-2])
    dy = 0.5 * (middle[:, 2:, 1:-1] - middle[:, :-2, 1:-1])
    dt = (a[1:] - a[:-1])[:, 1:-1, 1:-1]
    inner = lambda x, y: (x * y).mean(-1, keepdim=True)
    xx = inner(dx, dx)
    xy = inner(dx, dy)
    yy = inner(dy, dy)
    ridge = 0.06 * (xx + yy).clamp_min(1.0e-5)
    u = -inner(dx, dt)
    v = -inner(dy, dt)
    det = ((xx + ridge) * (yy + ridge) - xy.square()).clamp_min(1.0e-9)
    vel = torch.cat([(u * (yy + ridge) - v * xy) / det, (v * (xx + ridge) - u * xy) / det], -1).clamp(-3, 3)
    return moments(vel, inner(dt, dt))


def descriptor(z):
    assert z.shape[0] == 11 and z.shape[1] == 256
    energy = (z[1:] - z[:-1]).square().mean(-1)
    speeds = torch.stack((energy.mean(1), energy.topk(12, 1).values.mean(1)), 1).clamp_min(0).sqrt()
    return dict(flux=movement.flux(z[:-1], z[1:]), local=tangent(z), speed=speeds)


def anchor_distances(context, query):
    assert len(context) == 4
    scale = torch.pdist(context).square().mean().sqrt().clamp_min(1.0e-5)
    return (torch.cdist(query, context) / scale).asinh()


def triangulate(reference_actions, candidates, reference_motion, observed):
    # No correspondence between the candidates and observations is provided.
    # The output is an unrestricted pairwise matrix for ranking.
    distance = anchor_distances(reference_actions, candidates)
    observed_distance = anchor_distances(reference_motion, observed)
    return torch.cdist(observed_distance, distance).square() / 4


def marginal(reference_actions, candidates, reference_motion, observed):
    # Center the anchor pairs. Integrate uncertainty on unseen actuation
    # directions instead of committing to an extrapolated point estimate.
    def units(a, b):
        center = a.mean(0)
        r = a - center
        denom = r.square().sum(1).mean().sqrt().clamp_min(1.0e-5)
        return r / denom, (b - center) / denom

    x, q = units(reference_actions, candidates)
    y, o = units(reference_motion, observed)
    k = x @ x.T
    noise = 0.25
    reg = k + noise * torch.eye(len(x), device=x.device)
    influence = torch.linalg.solve(reg, x @ q.T).T
    projected = influence @ y
    unexplained = ((q - influence @ x) * q).sum(-1).clamp_min(0.0)
    variance = noise + unexplained
    return torch.cdist(o, projected).square() / variance[None, :] + variance.log()[None, :]
