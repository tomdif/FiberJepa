"""Compact replay integrity and path shortening."""

import pytest
import torch

from experiments.tempo.beam_report import OUTPUT, audit, read
from experiments.tempo.wedge import omit


def test_omit_every_position_and_respect_actuator_limit():
    x = torch.tensor([[[1.0, -1.0], [0.0, 0.0], [-0.25, 0.5]]])
    options = omit(x, 2)
    assert options.shape == (1, 6, 2, 2)
    for k in range(3):
        assert torch.equal(options[0, k], torch.cat((x[0, :k], x[0, k + 1 :])))
    assert options.abs().max() <= 1
    torch.testing.assert_close(options[0, 3:].sum(1), x.sum(1).expand(3, 2))


def test_branches_keep_distinct_puzzles_and_all_noise_trials():
    record = read(OUTPUT)
    assert audit(record) == record["summary"]
    record["corner"]["noise"].pop()
    with pytest.raises(ValueError, match="Perturbation"):
        audit(record)
    record = read(OUTPUT)
    record["branches"][0][2] = 25
    with pytest.raises(ValueError, match="gap"):
        audit(record)
