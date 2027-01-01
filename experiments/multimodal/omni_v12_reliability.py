"""Check the frozen model locally before scoring unseen actions.

Only earlier context images and logged controls can determine the choice.
If the observed visual forecast errors are worse than simply retaining
the observation, use the short-context motion estimate instead.
"""

import torch
from torch.nn import functional as F


def trust(copy_loss, actual):
    assert copy_loss.shape == actual.shape == (4,)
    if not torch.isfinite(copy_loss).all() or not torch.isfinite(actual).all():
        raise ValueError("Nonfinite")
    # Keep the original method when the information is ambiguous.
    return bool(actual.sum() <= copy_loss.sum() or (actual > copy_loss).sum() < 3)


@torch.inference_mode()
def check(net, earlier, actions):
    """Check every earlier command against the observation and other commands."""
    assert len(earlier) == 5 and actions.shape[:2] == (4, 4)
    d = actions.shape[2]
    z = earlier[:-1]
    y = earlier[1:]
    batch = z.repeat_interleave(4, 0)
    u = F.pad(actions.repeat(4, 1, 1), (0, 8 - d))
    mask = z.new_zeros((16, 8))
    mask[:, :d] = 1
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
        a, b = net.world.step_twin(batch, torch.zeros_like(batch), u, mask)
    pred = F.layer_norm(0.5 * (a.float() + b.float()), (z.shape[-1],))
    distances = (pred - y.repeat_interleave(4, 0)).square().mean((-1, -2)).reshape(4, 4).cpu()
    copy = (z - y).square().mean((-1, -2)).cpu()
    use = trust(copy, distances.diagonal())
    return dict(copy=copy.tolist(), distances=distances.tolist(), select="world" if use else "flux")
