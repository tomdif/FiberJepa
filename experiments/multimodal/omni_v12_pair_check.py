"""Ask which model distinguishes observed action effects in the available past.

Each comparison removes *both* candidate command/image pairs from the context.
Showing either to the learner would let it win by exact recall. The procedure
uses four past transitions, never a test target or a domain indicator.
"""

import itertools

import torch


def margin(cost):
    # Positive if the two commands jointly explain their observations better
    # than they would after exchanging the commands. Column biases cancel.
    assert cost.shape[-2:] == (2, 2)
    return (cost[..., 0, 1] + cost[..., 1, 0]) - (cost[..., 0, 0] + cost[..., 1, 1])


def win_count(scores):
    # Count in half-points for exact ties.
    return ((scores > 0).int() * 2 + (scores == 0).int()).sum(-1)


def prefer(copy, world, head):
    if (
        copy.ndim != 2
        or copy.shape[1] != 4
        or world.shape != (*copy.shape, 4)
        or head.shape != (len(copy), 6, 2, 2)
    ):
        raise ValueError("expected four past effects and six candidate pairs")
    if not all(q.isfinite().all() for q in (copy, world, head)):
        raise ValueError("nonfinite evidence")
    diag = world.diagonal(dim1=1, dim2=2)
    suspect = ((diag > copy).sum(-1) >= 3) & (diag.sum(-1) > 2 * copy.sum(-1))
    blocks = torch.stack([world[:, [i, j]][:, :, [i, j]] for i, j in itertools.combinations(range(4), 2)], 1)
    base_wins = win_count(margin(blocks))
    head_wins = win_count(margin(head))
    # Never override a trustworthy default. Require a majority of pairs,
    # and prefer the incumbent whenever the histories cannot separate them.
    return suspect & (head_wins > 6) & (head_wins > base_wins), base_wins, head_wins


@torch.inference_mode()
def choose(model, actions, observations, copy, world):
    if actions.shape[1] != 4 or observations.shape[1] != 4:
        raise ValueError("exactly four historical command blocks are required")
    choices = list(itertools.combinations(range(4), 2))
    held = torch.tensor(choices, device=actions.device)
    seen = held.flip(0)

    def pick(x, ind):
        return x[:, ind].flatten(0, 1)

    scores = model.cost(
        pick(actions, seen), pick(observations, seen), pick(actions, held), pick(observations, held)
    )
    return prefer(copy, world, scores.reshape(len(actions), 6, 2, 2))
