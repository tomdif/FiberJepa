"""Keep only control changes identifiable from disjoint parts of a session."""

import torch

from . import omni_v12_control_permutation as original

BLOCK = original.BLOCK
CALIBRATE = original.CALIBRATE
VALIDATE = original.VALIDATE
action = original.action
core = original.core


def stable(maps):
    # A permutation is a collection of cycles. Applying only some edges of
    # a cycle can erase or duplicate a channel, so take the whole cycle or none.
    n = maps.shape[-1]
    main = maps[0]
    agree = maps.eq(main[None]).all(0).all(-1).tolist()
    follow = main.abs().argmax(1).tolist()
    assert sorted(follow) == list(range(n))
    result = torch.eye(n, device=main.device, dtype=main.dtype)
    done = set()
    for j in range(n):
        if j in done:
            continue
        group = []
        i = j
        while i not in done:
            group.append(i)
            done.add(i)
            i = follow[i]
        if all(agree[i] for i in group):
            result[group] = main[group]
    assert torch.equal(result @ result.T, torch.eye(n, device=main.device, dtype=main.dtype))
    return result


@torch.inference_mode()
def decide(net, ref, u, mask):
    n = CALIBRATE + VALIDATE
    assert (
        u.shape == (n, 4, 4, 8)
        and mask.shape == (8,)
        and torch.equal(mask > 0, torch.arange(8) < int(mask.sum()))
    )
    assert ref.shape == (n, 4, 7, 7, 8)
    y = net.observe(ref)
    k = CALIBRATE
    identity = torch.eye(8)
    maps = torch.stack(
        [
            original.propose(net, u[idx], y[idx], mask)
            for idx in (slice(0, k), slice(0, k // 2), slice(k // 2, k))
        ]
    )
    repair = stable(maps)
    compare = original.measures(net, u[k:], y[k:], mask, torch.stack((identity, repair)))
    advantage = compare[1] - compare[0]
    take = bool((advantage > 0).all() and advantage.sum() > original.CUTOFF)
    return (repair if take else identity), dict(
        proposed=repair.tolist(), take=take, validation=advantage.tolist(), evidence=maps.tolist()
    )
