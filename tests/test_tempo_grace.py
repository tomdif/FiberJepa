import pytest
import torch

from experiments.tempo.grace import AFTER, choose


@pytest.mark.parametrize("delay", list(AFTER.values()))
def test_grace_delay(delay):
    near = torch.tensor([True, False, False])
    prob = torch.zeros(3, 16)
    prob[:, 2:] = 0.5
    for t in range(41):
        result = choose(torch.tensor(16.0 - t), near, delay, prob)
        assert result.shape == (3, 1)
        assert result[1] == result[2]
        if t < 16:
            assert (result == 16 - t).all()
        if t < 25:
            assert result[0] == 16 - t
        else:
            assert (result == 14.0).all()
        if t >= 21 or (delay == 14 and t >= 16):
            assert result[1] == 14
        elif t >= 16:
            assert result[1] >= 1
            assert result[1] <= 21 - t
    if delay <= 0:
        prob[2] = 0
        assert choose(torch.tensor(0.0), near, delay, prob).tolist() == [[0.0], [3.0], [5.0]]
