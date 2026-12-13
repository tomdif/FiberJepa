import numpy as np
import pytest
import torch

from fiber import duration
from fiber.path_prior import basis


@pytest.fixture
def training():
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    from experiments.shared import continuation_fit

    return continuation_fit


def fixture():
    track = torch.zeros((4, 26, 19))
    track[:, :, 0] = torch.arange(26) * 0.001
    track[:, :, 4] = 1
    track[:, :, 6:9] = 0.5
    track[:, :, 9] = 1
    track[:, :, 12] = 1
    actions = torch.zeros((4, 25, 5))
    actions[:, :, 0] = torch.arange(1, 26) * 0.01
    return track, actions


@pytest.mark.parametrize("moves", [10, 15, 20])
def test_finish_has_one_command_before_exact_target(moves, training):
    section, example = training.section, training.example
    track, u = fixture()
    early = section("start", moves, track, u)
    a = section("finish", moves, track, u)
    b = section("masked", moves, track, u)
    assert torch.equal(early[0], track[:, 0])
    assert torch.equal(early[1], track[:, moves])
    assert torch.equal(early[2], u[:, :moves])
    assert not early[3].any() and not b[3].any()
    assert torch.equal(a[0], track[:, 25 - moves])
    assert torch.equal(a[1], track[:, 25])
    assert torch.equal(a[2], u[:, -moves:])
    assert torch.equal(a[3][:, 0], u[:, 24 - moves])
    mat = basis(moves, 10, "cpu") * (moves / 25) ** 0.5
    (x, t, w), (x0, t0, w0) = [example(v, mat, 10) for v in (a, b)]
    assert t.shape == (4, 10, 2)
    if moves == 10:
        assert not t[:, -1].any()
    assert torch.equal(t, t0) and torch.equal(w, w0)
    assert torch.equal(x[:, :8], x0[:, :8]) and torch.equal(x[:, 10:], x0[:, 10:])
    assert not x0[:, 8:10].any() and x[:, 8:10].any()
    assert torch.allclose(x[:, 8], a[3][:, 0, 0] * 8)


def test_duration_preserves_alternating_slots_and_does_not_mutate():
    src = {k: torch.linspace(10, 75, 64) for k in range(1, 8)}
    new = duration.mixed(src)
    for k, values in new.items():
        assert torch.equal(src[k], torch.linspace(10, 75, 64))
        assert torch.equal(values[1::2], src[k][1::2])
        assert (values[::2] == max(10, 5 * k)).all()
    with pytest.raises(ValueError):
        duration.mixed({0: torch.zeros(64)})


def test_choice_stream_is_private_and_balanced(training):
    schedule = training.schedule
    x = schedule(0)
    assert x.shape == (3, 2000, 192)
    assert x.min() == 0 and x.max() < 33218
    assert np.array_equal(x, schedule(0))
    assert not np.array_equal(x, schedule(42))
