"""Invariant changes, disjoint requests, field masks and the command crossing design."""

import numpy as np
import pytest
import torch

from experiments.multimodal import tempo_capture as data
from experiments.multimodal import tempo_phrases as phrases
from experiments.multimodal import tempo_request as train
from experiments.multimodal import tempo_scoring as score
from experiments.multimodal import tempo_words as words
from fiberjepa import request, tempo
from fiberjepa.rate import Rate


def basis():
    return tempo.Directions([[10, 0.58], [8, 0.57], [8.01, 0.47], [6, 0.56]])


@pytest.mark.parametrize("method", ["arc", "energy", "chord"])
def test_clocks_ignore_units_origins_and_orientations(method):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 21, 6))
    q = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    u = tempo.clock(x, method=method)
    v = tempo.clock((4.7 * x + 1.23) @ q + rng.normal(size=6), method=method)
    np.testing.assert_allclose(v, u, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError):
        tempo.clock(np.ones_like(x), method=method)


def test_preserves_exact_stops_and_total_distance():
    x = torch.tensor([[1.0, 2.0, 1.0, 0.0, 0.0]])
    net = Rate().eval()
    pred = net(x)
    torch.testing.assert_close(pred.sum(1), torch.ones(1))
    assert not pred[:, 3:].count_nonzero()
    assert sum(p.numel() for p in net.parameters()) == 5121
    torch.testing.assert_close(pred, net(x * 17))
    with pytest.raises(ValueError):
        net(torch.zeros_like(x))
    with pytest.raises(ValueError):
        net(-x)


def test_editable_coordinates_and_singular_centers():
    r = basis()
    np.testing.assert_allclose(r.encode(r.decode(r.proposals)), r.proposals, atol=1e-12)
    np.testing.assert_array_equal(r.choice(r.proposals), np.arange(6))
    np.testing.assert_allclose(r.proposals[1::2] - r.proposals[::2], [[0, 1]] * 3, atol=1e-12)
    with pytest.raises(ValueError):
        tempo.Directions(np.arange(8).reshape(4, 2))


def test_lesson_coverage_and_held_combinations():
    groups = data.seeds()
    assert len({i for row in groups.values() for i in row}) == 336
    for split in ("teach", "check"):
        assert data.SPLITS[split][-1] == (0, 2, 3, 4)
        assert set(y for _, y in words.words(split)[0]) == set(data.SEEN) | {6}
    a = phrases.pairs()
    assert len(a) == 672
    assert all(k == j % 7 for j, (_, k) in enumerate(a))
    for i in range(0, len(a), 7):
        for j in (0, 2, 4):
            assert len(a[i + j][0].split()) == len(a[i + j + 1][0].split())
    for k in data.CODES:
        w = data.schedule(k)
        assert np.all(np.diff(w) > -1e-12) and len(w) == 28
        assert w[-1] == 1


def test_masked_gradient_matches_one_variable_at_a_time():
    z = torch.zeros((5, 7), requires_grad=True)
    y = torch.tensor([*data.SEEN, 6])
    train.objective(z, y, "separate").backward()
    assert z.grad[:, :3].abs().sum(1).gt(0).tolist() == [True, True, False, True, False]
    assert z.grad[:, 3:5].abs().sum(1).gt(0).tolist() == [False, True, True, False, False]
    assert z.grad[:, 5:].abs().sum(1).gt(0).all()
    assert sum(p.numel() for p in request.Request().parameters()) == 178090


def test_crossing_has_no_oracle_route_through_missing_combinations():
    r = basis()
    k = np.arange(672) % 7
    z = (
        32
        * np.column_stack(
            [np.eye(4)[k // 2, :3], np.eye(2)[k % 2], np.eye(2)[(k == 6).astype(int)]]
        )[None]
    )
    np.testing.assert_array_equal(request.edits(z, r)[0], k)
    z[:, np.isin(k, [1, 3, 5])] = np.arange(7)
    visual = np.tile(r.proposals, (128, 1, 1))
    visual[:, [0, 1, 4, 5]] = 100
    end = np.zeros((128, 6))
    for rule, want in [("sum", 1.0), ("plain", 0.5), ("reverse", 0.0), ("fields", 1.0)]:
        d = score.episode(r, z, visual, end, rule=rule)
        assert d["solved"].shape == (128, 24)
        np.testing.assert_array_equal(d["solved"], want)
    end[:, 5] = 5.001
    d = score.episode(r, z, visual, end)
    np.testing.assert_array_equal(d["exact"], 1.0)
    np.testing.assert_array_equal(d["solved"], 0.75)
    assert score.interval(d["solved"], draws=20)["ci95"] == [75.0, 75.0]
