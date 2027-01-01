"""Fit one hidden actuator basis using frozen prediction in both time directions.

A session provides three ordinary RGB/action histories. Two determine a
continuous rotation or reflection. The last can only reject that choice.
No parameters of the networks are updated. No task IDs or rewards are used.
"""

import torch
from torch.nn import functional as F

from . import omni_v12_alignment as basis
from . import omni_v12_predecessor as reverse

NITER = 12
CUTOFF = 0.10


def pack(rows):
    prev, x, y, u = [
        torch.cat(a, 0) if i < 3 else torch.stack(a) for i, a in enumerate(zip(*rows, strict=True))
    ]
    return prev.float(), x.float(), y.float(), u.float()


def distance(forward, backward, data, mat):
    prev, x, y, u = data
    n, k, d = len(x), len(mat), u.shape[-1]
    a = torch.einsum("ntd,kde->knte", u, mat).reshape(k * n, 4, d).clamp(-1.0, 1.0)
    a = F.pad(a, (0, 8 - d))
    mask = a.new_zeros(len(a), 8)
    mask[:, :d] = 1.0
    start = x.repeat(k, 1, 1)
    end = y.repeat(k, 1, 1)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        fa, fb = forward.step_twin(start, (x - prev).repeat(k, 1, 1), a, mask)
        fm = F.layer_norm(0.5 * (fa.float() + fb.float()), (start.shape[-1],))
        bm = reverse.step(backward, end, torch.zeros_like(end), a, mask)

    def diff(err):
        return err.square().mean((-1, -2)).reshape(k, n)

    return torch.stack([diff(fm - end), diff(bm - start)], -1)


def loss(errors):
    # Logarithms let the two directions compete on relative evidence.
    return (errors + 0.001).log().mean((1, 2))


def polar(x):
    a, _, b = torch.linalg.svd(x.double(), full_matrices=False)
    return (a @ b).to(x)


def update(point, grad, rate):
    # Remove the normal component before retracting to the orthogonal group.
    tangent = 0.5 * (grad - point @ grad.transpose(-1, -2) @ point)
    norm = tangent.square().sum((-1, -2), keepdim=True).sqrt().clamp_min(1.0e-7)
    return polar(point - rate * tangent / norm)


def choose(scores):
    # Candidate order is identity, gradient, optimized and signed projection.
    # A third independent episode never gets a vote in ranking candidates.
    assert len(scores) == 3
    averaged = torch.stack([loss(x) for x in scores])
    selected = int(averaged[:2].mean(0).argmin())
    rel = []
    for s in scores:
        improvement = ((s[0] - s[selected]) / (0.001 + s[0])).clamp(-1.0, 1.0)
        rel.append(improvement.mean(0))
    margins = torch.stack(rel)
    return (selected if margins.min() > CUTOFF else 0), dict(proposal=selected, margins=margins.tolist())


def infer(forward, backward, history, d):
    n = [len(x) for x in history]
    assert len(history) == 3
    if min(n) < 2:
        return torch.eye(d), dict(samples=n, pick=0, reason="insufficient")
    with torch.inference_mode(False), torch.enable_grad():
        # Clone observed states outside inference mode for derivative queries.
        data = [tuple(x.detach().clone() for x in pack(v)) for v in history]
        train = [torch.cat([x, y]) for x, y in zip(data[0], data[1], strict=True)]
        eye = torch.eye(d, device=train[0].device)
        empty = torch.zeros_like(eye)[None].requires_grad_()
        first = loss(distance(forward, backward, train, empty)).sum()
        slope = torch.autograd.grad(first, empty)[0]
        initial = polar(-slope)[0]
        # Orthogonal transformations have two disconnected components.
        # Flip the least constrained singular direction for the second start.
        l, _, r = torch.linalg.svd(-slope[0].double(), full_matrices=False)
        l[:, -1] *= -1
        other = (l @ r).float()
        point = torch.stack([initial, other])
        best = point
        quality = torch.full((len(point),), torch.inf, device=point.device)
        trace = []
        for i in range(NITER):
            point = point.detach().requires_grad_()
            error = loss(distance(forward, backward, train, point))
            g = torch.autograd.grad(error.sum(), point)[0]
            with torch.no_grad():
                best = torch.where((error < quality)[:, None, None], point, best)
                quality = torch.minimum(quality, error)
                trace.append(error.detach())
                point = update(point, g, 0.65 * (0.82**i))
        exact = torch.stack([basis.nearest_signed(x) for x in best]).to(eye)
        candidates = torch.cat([eye[None], initial[None], best, exact])
        assert not candidates.requires_grad
    with torch.no_grad():
        scores = [distance(forward, backward, v, candidates) for v in data]
        pick, info = choose(scores)
    return candidates[pick].cpu(), dict(
        samples=n,
        pick=pick,
        gate=info,
        trace=torch.stack(trace).tolist(),
        bank=candidates.tolist(),
        errors=[v.tolist() for v in scores],
    )
