from types import SimpleNamespace

import pytest
import torch

from experiments.reaching.diagnostic import candidate, groups, interventions, replace


def test_candidate_handles_high_pusht_ids_and_ties():
    ids = torch.tensor([[1, 255, 250], [64, 0, 193], [131, 97, 16]])
    scores = torch.tensor([[1.0, 3.0, 3.0], [1.0, 2.0, 5.0], [4.0, 1.0, 3.0]])
    for order in ([0, 1, 2], [1, 2, 0]):
        assert candidate(scores[:, order], ids[:, order]).tolist() == [250, 193, 131]
    with pytest.raises(ValueError, match="Input scores"):
        candidate(scores * torch.nan, ids)


def test_diagnostic_only_replaces_the_requested_coordinates_inside_each_bank():
    g = groups()
    all_idx = [i for row in g.values() for i in row]
    assert all_idx == list(range(239))
    edits = interventions(g)
    assert edits["all_path"] == list(range(111, 239))
    assert edits["path_similarity"] == list(range(149, 239))
    x = torch.arange(2 * 63 * 239, dtype=torch.float32).reshape(2, 63, 239)
    original = x.clone()
    net = SimpleNamespace(mean=torch.arange(239.0))
    y = replace(x, edits["path_similarity"], "constant", net)
    assert torch.equal(y[:, :, :149], x[:, :, :149])
    assert torch.equal(y[:, :, 149:], x[:, :, 149:].mean(1, keepdim=True).expand_as(y[:, :, 149:]))
    z = replace(x, edits["all_path"], "center", net)
    assert torch.equal(z[:, :, 111:], net.mean[111:].expand_as(z[:, :, 111:]))
    assert torch.equal(z[:, :, :111], x[:, :, :111])
    assert torch.equal(original, x)
