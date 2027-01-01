"""Use the same encoder output for byte-identical inputs within an example.

Different rows of a GPU kernel can round slightly differently. Normalizing
the difference of two copies of the same image can amplify that roundoff.
Only exact equality of the input pixels is used. Never threshold small motion.
"""

import torch


def representatives(images):
    n, k = images.shape[:2]
    assert images.ndim == 5 and images.shape[-1] == 3 and images.dtype == torch.uint8 and k > 0
    rows = torch.arange(k, device=images.device).expand(n, k).clone()
    for j in range(1, k):
        duplicate = (images[:, :j] == images[:, j : j + 1]).flatten(2).all(-1)
        first = duplicate.long().argmax(1)
        rows[:, j] = torch.where(duplicate.any(1), first, rows[:, j])
    return rows


def bind(z, rows):
    assert z.ndim == 3 and rows.shape == z.shape[:2]
    return torch.gather(z, 1, rows[..., None].expand_as(z))
