"""Optional weak text supervision from recorded image-plane displacements.

No audio is paired with a robot trajectory during training. The existing
word encoder provides the desired-effect vector. Do not use the directive
as a label for blind outcomes or as input to action-conditioned forecasts.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from fiber.multimodal import Signal, encode_text

WORDS = ("right", "left", "down", "up")
# The two archives with observed agent x,y in image coordinates.
CARTESIAN = ("tworoom", "pusht", "explore")


def direction(delta):
    """Dominant signed axis. In the image plane y increases downwards."""
    if delta.ndim != 2 or delta.size(-1) != 2:
        raise ValueError("Expected pairs of image-plane displacements")
    dim = delta.abs().argmax(1)
    sign = delta.gather(1, dim[:, None]).squeeze(1) < 0
    return 2 * dim + sign.long()


def teach(model, scene, w, ds, random):
    current = w.history["state"].values[:, -1]
    future = w.future["state"][:, -1]
    delta = future[:, :2] - current[:, :2]
    deviation = delta.new_tensor(ds.stats["state"][1][:2])
    label = direction(delta * deviation)
    # These descriptions are derived from the target during training.
    # They specify a desired effect for a separate, goal-conditioned query.
    with torch.no_grad():
        text = encode_text(WORDS, device=current.device)
        codes = model.target({"text": Signal.now(text)}, check=False)
        desired = codes.index_select(0, label)
    goal = model.predict(scene, [("state", 8), ("action", 8)], cue=desired, check=False)
    next_state = goal.values[:, 0, : current.shape[-1]]
    action = goal.values[:, 1, : w.plan.shape[-1]]
    pos = F.smooth_l1_loss(next_state, future, reduction="none", beta=0.25).mean(1)
    act = F.smooth_l1_loss(action, w.plan.mean(1), reduction="none", beta=0.15).mean(1)
    intent = next_state[:, :2] - current[:, :2]
    angular = 1.0 - F.cosine_similarity(intent, delta, dim=1, eps=0.03)
    # A near-stationary window supplies almost no directional information.
    mass = (delta.norm(dim=1) / 0.18).clamp(0.0, 1.0)
    known = (random[:, 0] < 0.78).float()
    return ((pos + act + 0.4 * known * angular) * mass).sum() / mass.sum().clamp_min(1)
