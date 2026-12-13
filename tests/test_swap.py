import numpy as np
import torch

from experiments.slip.swap import LANES, REPEATS, SLICE, G, alternatives
from experiments.slip.swap_report import reduce_errors


def test_strict_grip_swaps():
    raw = torch.arange(2 * SLICE).view(-1, 1).float()
    q = alternatives(raw).view(2, G, LANES, REPEATS, 3 * G + 1)
    assert torch.count_nonzero(q[..., -1]) == 0
    own = raw.view(2, G, LANES, REPEATS)
    for j, u in enumerate((own, own.roll(4, 3), own.roll(12, 2))):
        for k in range(G):
            slot = q[..., j * G + k]
            assert torch.equal(slot, u.roll(k, 1))
            assert torch.equal(slot.flatten().sort().values, raw.flatten())
            assert torch.equal(slot // SLICE, own // SLICE)


def test_wrong_grip_means_exclude_own_coefficient():
    ids = np.arange(16, dtype=float)
    data = np.broadcast_to(ids[None, None, None, None, :, None], (2, G, LANES, REPEATS, 16, 2))
    out = reduce_errors(data)
    assert out.shape == (2, G, 2, 7)
    np.testing.assert_array_equal(out[0, 1, 1], [0, 2.5, 5, 7.5, 10, 12.5, 15])
