"""Use duplicated action tapes to relate observations without camera metadata at training time."""

from collections import defaultdict

import numpy as np
import torch

MODES = ["synchronous", "shifted"]


def partners(commands, masks):
    # No episode, camera or environment labels enter this lookup.
    u = commands.detach().cpu().contiguous().numpy()
    m = masks.detach().cpu().contiguous().numpy()
    assert u.shape == (len(m), 10, 4, 8) and m.shape[1] == 8
    assert np.isfinite(u).all() and not np.any(u * (1 - m[:, None, None, :]))
    groups = defaultdict(list)
    for i, p in enumerate(u):
        if np.any(p[1:] != p[:1]):
            groups[(m[i].tobytes(), p.tobytes())].append(i)
    alt = torch.arange(len(u))
    for group in groups.values():
        if len(group) == 2:
            i, j = group
            alt[i] = j
            alt[j] = i
    assert torch.equal(alt[alt], torch.arange(len(u)))
    return alt


def exchange(flow, ids, other, flags, mode):
    assert mode in MODES and len(ids) == len(flags)
    sibling = other[ids]
    active = flags & (sibling != ids)
    x = flow[ids]
    past = flow[sibling, :4]
    if mode == "shifted":
        past = past.roll(1, 1)
    # Paired views share all 40 commands. Only their earlier images differ.
    x[:, :4] = torch.where(active[:, None, None, None, None], past, x[:, :4])
    return x
