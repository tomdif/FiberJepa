import pytest
import torch

from experiments.tempo.lookahead import duration, moments


def scene():
    x = torch.zeros(2, 15)
    x[:, 4] = 1.0
    y = x[:, None, None, :].repeat(1, 3, 14, 1)
    y[:, 0, 4:, 2] += 2.0
    y[:, 0, 6:, 2] += 10.0
    y[:, 1, 7:, 5] += 0.2
    return x, y


def test_movement_or_turn_selects_first_contact_and_half_distance():
    x, y = scene()
    a = moments(x, y, torch.tensor(16.0), "progress")
    assert a[0, 0].tolist() == [3, 5, 7, 10, 14]
    assert a[0, 1].tolist() == [4, 8, 8, 11, 14]
    assert a[0, 2].tolist() == [7, 14, 14, 14, 14]
    q = moments(x, y, torch.tensor(16.0), "contact")
    assert q[0, 0].tolist() == [3, 4, 5, 6, 8]
    assert q[0, 2].tolist() == [12, 13, 14, 14, 14]


@pytest.mark.parametrize("mode", ["early", "progress", "contact"])
def test_no_candidate_can_reach_past_the_entry_cutoff(mode):
    x, y = scene()
    for left in (16.0, 7.0, 3.0, 2.0, 1.0, 0.0, -8.0):
        a = moments(x, y, torch.tensor(left), mode)
        assert a.shape == (2, 3, 5)
        assert a.min() >= 1 and a.max() <= max(1, min(14, left - 1))
        assert a.diff(dim=-1).min() >= 0
    with pytest.raises(ValueError):
        moments(x, y, torch.tensor(5.0), "unknown")


def test_a_later_forecast_is_charged_for_elapsed_time_until_entry():
    at = torch.tensor([[[2, 4, 7]]])
    cdf = torch.ones(1, 1, 3, 16)
    eta = duration(cdf, at, torch.tensor(13.0), torch.tensor([[5]]))
    assert eta.tolist() == [[[2.0, 4.0, 5.0]]]
    zero = duration(cdf * 0.0, at, torch.tensor(13.0), torch.tensor([[7]]))
    assert zero.tolist() == [[[27.5, 29.5, 7.0]]]
