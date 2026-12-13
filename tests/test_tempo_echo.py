import numpy as np
import torch

from experiments.tempo.echo import discrepancy, ranks, relationship
from experiments.tempo.echo_trial import adjust, moments


def test_ranking_and_tail_ties():
    a = np.array([2, 1, 2, 3, 2, 0])
    assert np.array_equal(ranks(a), np.array([3, 1, 3, 5, 3, 0]))
    assert relationship(a, a) == dict(rho=1.0, top=1, flagged=1)


def test_each_row_adjusts_only_its_shortlist_and_favors_agreement():
    score = torch.tensor([[0.0, 0.2, 0.4], [0.3, 0.2, 0.1]])
    ids = score.topk(2, largest=False).indices
    diff = discrepancy(
        torch.tensor([[[0.2, 0.4], [0.0, 0.0]], [[1.0, 0.0], [1.0, 0.0]]]), torch.zeros(2, 2, 2)
    )
    out = adjust(score, ids, diff, 1.0)
    assert torch.equal(adjust(score, ids, diff, 0), score)
    assert torch.equal(out[1], score[1]) and out[0, 2] == score[0, 2]
    assert out[0].argmin() == 1 and adjust(score, ids, diff, -1)[0].argmin() == 0


def test_shortened_forecast_stops_at_entry():
    x = torch.zeros(2, 15)
    y = x[:, None, None].expand(2, 3, 14, -1).clone()
    y[:, 0, 3:, 3] = 5
    y[:, 1, 4:, 4] = 0.17
    v = moments(x, y, torch.tensor(6.0), "onset")
    assert v[0].tolist() == [[3, 4, 5], [4, 5, 5], [5, 5, 5]]
    assert moments(x, y, torch.tensor(-1.0), "three").max() == 0
    assert moments(x, y, torch.tensor(3.0), "one").shape == (2, 3, 1)
