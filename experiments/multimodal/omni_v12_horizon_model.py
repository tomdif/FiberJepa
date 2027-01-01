"""Train a single visual cost on both progress and intervention discrimination.

The spatial map only observes the goal. Close to a command, accuracy at
matching its predicted effect is essential. At longer range we also want
the ordering of states to be consistent with progress in prior experience.
"""

import torch
from torch.nn import functional as F

from . import omni_v12_ordinal as ordinal


def assignment(weights, errors):
    # The first column is the logged command during training, the others
    # are independent negative samples from the same clip. No action label
    # or alternative is an input to the spatial network.
    assert errors.shape[1:] == (4, 256) and weights.shape == (len(errors), 256)
    differences = errors[:, 1:] - errors[:, :1]
    scaled = differences / differences.abs().mean(-1, keepdim=True).clamp_min(1.0e-5)
    separations = (scaled * weights[:, None]).mean(-1)
    # Prefer uniform weighting when it is already correct. Preserve its
    # positive margin until the difference reaches one quarter of the
    # total absolute variation across the image.
    baseline = scaled.mean(-1).clamp(0.0, 0.25)
    keep = F.relu(baseline - separations)
    return (F.softplus(-4 * separations) + 4 * keep).mean()


def objective(w, early, late, errors, kind):
    rank = ordinal.loss(w, early, late)
    if kind == "order":
        return rank
    if kind != "paired":
        raise ValueError("unknown objective")
    # Include both the same-effort progress test and the action test at
    # the identical goal. One common map, with no horizon inputs.
    baseline = ordinal.gap(torch.ones_like(w), early, late).clamp(0.0, 0.25)
    keep = F.relu(baseline - ordinal.gap(w, early, late)).mean()
    return rank + 4 * keep + assignment(w, errors)
