"""One frozen action-conditioned predictor across arbitrary visual records.

A transferable image-motion descriptor compares both orders of pairs of
neighboring patches across time. A static scene cancels exactly, and
reversing time negates the measurement. Four disjoint earlier transitions
identify the commanded motion in that camera basis. The current outcome
is used only after prediction for ranking and evaluation.
"""

import torch
from torch.nn import functional as F


def flux(start, end):
    """Antisymmetric cross-correlation on 16 by 16 patch embeddings."""
    assert start.shape == end.shape and start.shape[-2] == 256
    a, b = [F.normalize(x.float(), dim=-1).unflatten(-2, (16, 16)) for x in (start, end)]
    values = []
    for k in (1, 2, 3):
        for i, j in ((0, k), (k, 0), (k, k), (k, -k)):
            s = (slice(None, 16 - i), slice(max(-j, 0), 16 - max(j, 0)))
            t = (slice(i, None), slice(max(j, 0), 16 + min(j, 0)))
            x = a[..., s[0], s[1], :] * b[..., t[0], t[1], :]
            y = b[..., s[0], s[1], :] * a[..., t[0], t[1], :]
            values.append((x - y).sum(-1).mean((-1, -2)))
    return torch.stack(values, -1)


def codes(commands):
    # One coefficient vector per possible next command. Center the fit
    # on the earlier examples so a camera-specific constant cancels.
    assert commands.ndim == 3 and commands.shape[:2] == (10, 4)
    u = commands.float().mean(1)
    avg = u[:4].mean(0)
    x = u[:4] - avg
    y = u[4:] - avg
    M = x @ x.T
    reg = 0.12 * M.diag().mean().clamp_min(1.0e-5)
    w = torch.linalg.solve(M + reg * torch.eye(4, device=M.device), x @ y.T).T
    return w - w.mean(1, keepdim=True) + 0.25


@torch.inference_mode()
def anticipate(net, z, cmd):
    """z contains only the observed states up to and including the query start.
    The first five frames supply the fixed context. Candidate order is random.
    There is no output-state input here."""
    assert len(z) == 6 and len(cmd) == 10
    d = cmd.shape[-1]
    current = z[-1:]
    mask = z.new_zeros((6, 8))
    mask[:, :d] = 1
    # Current observation only. Avoid a link between known action history
    # and candidate order, even when scoring contiguous held-out blocks.
    batch = current.expand(6, -1, -1)
    u = F.pad(cmd[4:], (0, 8 - d))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
        a, b = net.world.step_twin(batch, torch.zeros_like(batch), u, mask)
    forecast = F.layer_norm(0.5 * (a.float() + b.float()), (current.shape[-1],))
    w = codes(cmd)
    delta = (z[1:5] - z[:4]).float().flatten(1)
    fx = flux(z[:4], z[1:5])
    return dict(
        world=forecast,
        dense=w @ delta,
        shifted=w @ delta.roll(1, 0),
        flux=w @ fx,
        scrambled=w @ fx.roll(1, 0),
        opposite=-(w @ fx),
    )


def errors(current, future, prediction):
    target = (future - current).float().reshape(1, -1)
    cue = flux(current, future)
    result = {}
    for k, x in prediction.items():
        if k == "world":
            result[k] = (x - future).square().mean((-1, -2))
        else:
            y = target if k in ("dense", "shifted") else cue
            result[k] = (x - y).square().mean(1)
    return result


def credit(matrix, answers):
    # Fractional credit for ties, including identical controls.
    assert matrix.shape == (6, 6)
    best = matrix.amin(-1, keepdim=True)
    match = matrix == best
    return match[torch.arange(6), answers].float() / match.sum(1)
