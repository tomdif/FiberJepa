import numpy as np
import pytest
import torch

from experiments.tempo.tournament import (
    BATCH,
    CHOICES,
    LANES,
    REPEATS,
    STEPS,
    H,
    Take,
    scene,
    schedule,
    verify,
)


def test_repeated_scene_is_independent_of_run_order():
    x = scene(3)
    y = scene(3)
    z = scene(5)
    np.testing.assert_equal(x[2], y[2])
    assert x[:2] == y[:2] and x[-1] == y[-1]
    assert x[:2] != z[:2] and x[-1] != z[-1]
    assert len(np.unique(x[2].reshape(LANES, -1), axis=0)) == LANES


def test_take_reorders_only_the_assigned_choice():
    paths = torch.randn(BATCH, 8, H, 2)

    class Solver:
        def solve(self):
            return paths.clone(), torch.zeros(BATCH)

    order = schedule("cpu")
    assert order.shape == (STEPS, BATCH)
    assert not order[3:].any()
    selector = Take(Solver(), order)
    for i in (0, 1, 3):
        selector.time = i
        out, _ = selector.solve()
        assert torch.equal(selector.proposed, paths[torch.arange(BATCH), order[i]])
        assert torch.equal(out[:, 0], selector.proposed)
        assert torch.equal(out.sort(1).values, paths.sort(1).values)


def test_only_repeated_puzzles_with_the_issued_command_are_counted():
    record = dict(
        code=np.zeros((BATCH, STEPS + 1, 6), np.float32),
        goal=np.zeros((BATCH, 6), np.float32),
        boxes=np.zeros((BATCH, 8), np.float32),
        action=np.zeros((BATCH, STEPS, 2), np.float32),
        proposal=np.zeros((BATCH, CHOICES, H, 2), np.float16),
    )
    record["goal"][:, 2] = 12
    verify(record)
    record["action"][1, 3, 0] = 0.2
    with pytest.raises(ValueError, match="Wrong proposal"):
        verify(record)
    record["proposal"][1, 3, 0, 0] = 0.2
    verify(record)
    record["code"][REPEATS + 1, 0, 2] = 4
    with pytest.raises(ValueError, match="Unpaired"):
        verify(record)


def test_portable_audit_checks_the_public_training_records():
    from experiments.tempo.tournament_audit import count, match
    from experiments.tempo.tournament_fits import CURVES, audit, read

    x = np.array([[16] * 8, [17] * 8, [13, 22] * 4])
    r = count(x)["all_eight"]
    assert (r["hits"], r["possible"], r["reliable"]) == (12, 2, 1)
    assert match({"x": 1.0}, {"x": 1.0 + 5e-15}) > 0
    with pytest.raises(ValueError):
        match({"x": 1.0}, {"x": 1.0 + 1e-9})
    with pytest.raises(ValueError):
        match({"x": 1.0}, {"x": 2.0})
    audit(read(CURVES))


def test_opening_moves_switch_back_with_no_new_warm_state():
    from types import SimpleNamespace
    from unittest.mock import patch

    from experiments.tempo.opening import Opening
    from fiber.tempo.recovery import Extend

    p = SimpleNamespace(search="old", solver="old", tick=0, n=1)
    with patch("experiments.tempo.opening.Packed", return_value="starter"):
        trial = Opening(p, "new", 1, False)
    choices = []
    with patch.object(Extend, "act", side_effect=lambda _: choices.append((p.search, p.solver))):
        for i in (0, 1, 16, 0):
            p.tick = i
            trial.act(None)
    assert choices == [("new", "starter"), ("old", "old"), ("old", "old"), ("new", "starter")]
