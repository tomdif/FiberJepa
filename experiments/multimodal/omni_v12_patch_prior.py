"""History-only estimates of patch reliability.

One estimated weight per patch, independent of any future action,
observation or ordering. Rows of the past cost matrix index the four
observed transitions and columns index the same four historical commands.
"""

import torch


def prior(earlier):
    if earlier.ndim != 4 or earlier.shape[1:3] != (4, 4) or earlier.shape[3] < 1:
        raise ValueError("expected batch, observation, command, patch")
    if not torch.isfinite(earlier).all() or (earlier < 0).any():
        raise ValueError("invalid earlier squared error")
    b, _, _, p = earlier.shape
    i = torch.arange(4, device=earlier.device)
    target = earlier[:, i, i]
    # Rank evidence is insensitive to the scale of activation. At most
    # four observations are independent so add two neutral observations.
    vote = (earlier - target[:, :, None]).sign().sum(2) / 3
    advantage = 1.0 + vote.sum(1) / 6.0
    variance = target.mean(1)
    floor = variance.mean(1, keepdim=True).clamp_min(1.0e-8)
    precision = floor / (variance + floor)

    def normalize(w):
        assert w.shape == (b, p)
        return w / w.mean(1, keepdim=True)

    return normalize(advantage), normalize(precision)
