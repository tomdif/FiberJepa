"""Put predictions of unequal influence on a common scale for one candidate set."""

import torch


def relative(cost):
    if cost.ndim < 1 or cost.shape[-1] < 2:
        raise ValueError("need at least two choices")
    if not torch.isfinite(cost).all():
        raise ValueError("invalid score")
    center = cost - cost.mean(-1, keepdim=True)
    rms = center.square().mean(-1, keepdim=True).sqrt()
    # Exact ties remain ties and cast no vote on another model's result.
    return center / rms.clamp_min(1.0e-7)


def decide(forward, backward, contextual, trust):
    if forward.shape != backward.shape or forward.shape != contextual.shape:
        raise ValueError("inconsistent candidates")
    if trust.shape != forward.shape[:-1] or trust.dtype != torch.bool:
        raise ValueError("one history decision per query")
    both = 0.65 * relative(forward) + 0.35 * relative(backward)
    adapted = 0.5 * relative(contextual) + 0.5 * relative(backward)
    return dict(normalized=both, paired=adapted, guard=torch.where(trust[..., None], forward, adapted))
