import pytest
import torch

from experiments.tempo.diversity import Capture, describe, diverse


def test_contact_codes_are_predictions_from_existing_steps():
    class Increment:
        count = 0

        def step(self, x, a):
            self.count += 1
            return x + a, x - a

    m = Increment()
    proxy = Capture(m)
    a = torch.arange(1.0, 7.0).view(1, 3, 2)
    y = proxy.rollout(torch.zeros(1, 2), a)
    assert m.count == 3 and y.tolist() == [[[1, 2], [4, 6], [9, 12]]]
    assert proxy.codes.tolist() == [[[-1, -2], [-2, -2], [-1, 0]]]


def test_pareto_front_keeps_top_and_rejects_repetition():
    x = torch.arange(24).float()[None] * 0.1
    z = torch.zeros(1, 24, 4)
    z[:, 9] = 1
    k = diverse(x, z, 1.0)
    assert k.tolist() == [[0, 1, 9, 2, 3, 4, 5, 6]]
    assert diverse(x, z, 0.0).tolist() == [list(range(8))]
    with pytest.raises(ValueError):
        diverse(x, z, -1.0)


def test_batched_selection_is_independent_and_unique():
    g = torch.Generator().manual_seed(297)
    f = torch.randn(13, 40, 16, generator=g)
    scores = torch.rand(13, 40, generator=g).sort(dim=1).values
    for protected in (1, 2, 4):
        ids = diverse(scores, f, 2.0, protect=protected)
        assert ids.shape == (13, 8)
        assert (ids[:, :protected] == torch.arange(protected)).all()
        assert ids.sort(1).values.diff(dim=1).min() > 0
        assert torch.equal(ids[:1], diverse(scores[:1], f[:1], 2.0, protect=protected))


@pytest.mark.parametrize("kind", ["code", "action", "motion", "pair"])
def test_retain_cannot_use_frames_beyond_entry(kind):
    x = torch.zeros(2, 15)
    y = torch.randn(2, 40, 14, 15)
    z = torch.randn(2, 40, 14, 32)
    a = torch.randn(2, 40, 14, 2)

    def get():
        return describe(x, y, z, a, torch.tensor(5.0), kind)

    before = get()
    for data in (y, z, a):
        data[:, :, 5:] = 1.0e4
    assert torch.equal(before, get())
