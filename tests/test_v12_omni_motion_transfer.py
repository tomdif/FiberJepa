"""First-principles checks for the streaming controller and transfer diagnostics."""

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.multimodal import omni_v12_consistency as session
from experiments.multimodal import omni_v12_flux as motion
from experiments.multimodal import omni_v12_reliability as gate
from experiments.multimodal import omni_v12_streaming as stream


def test_streaming_proposals_match_original_tree():
    path = Path(stream.__file__)

    def pick(file, fn):
        return next(
            x
            for x in ast.walk(ast.parse(file.read_text()))
            if isinstance(x, ast.FunctionDef) and x.name == fn
        )

    before = pick(path.with_name("omni_v10_clear_lewm_strict.py"), "run_episode")
    steps = next(x for x in before.body if isinstance(x, ast.While))
    after = pick(path, "choose")
    assert isinstance(after.body[-1], ast.Return)
    original = steps.body[: len(after.body) - 1]
    assert "n_exec =" in ast.unparse(original[-1])
    assert [ast.dump(a) for a in original] == [ast.dump(b) for b in after.body[:-1]]


def test_motion_reversal_and_zero():
    rng = torch.Generator().manual_seed(1981)
    a, b = torch.randn(2, 4, 256, 5, generator=rng)
    assert motion.flux(a, b).shape == (4, 12)
    assert torch.equal(motion.flux(a, b), -motion.flux(b, a))
    assert motion.flux(a, a).count_nonzero() == 0
    assert motion.flux(a, b).abs().sum() > 0


def test_action_query_permutation_equivariance_and_identical_actions():
    commands = torch.randn(10, 4, 7, generator=torch.Generator().manual_seed(212))
    indices = torch.tensor([1, 5, 3, 2, 0, 4])
    w = motion.codes(commands)
    swap = motion.codes(torch.cat([commands[:4], commands[4:][indices]]))
    torch.testing.assert_close(swap, w[indices])
    torch.testing.assert_close(w.sum(1), torch.ones(6))
    constant = motion.codes(torch.ones_like(commands))
    torch.testing.assert_close(constant, torch.full_like(w, 0.25))
    credit = motion.credit(torch.zeros(6, 6), indices)
    torch.testing.assert_close(credit, torch.full((6,), 1 / 6))


def test_fitting_does_not_depend_on_any_other_query():
    x = torch.randn((10, 4, 3), generator=torch.Generator().manual_seed(925))
    y = x.clone()
    y[5:] *= 4
    torch.testing.assert_close(motion.codes(x)[0], motion.codes(y)[0])
    z = x.clone()
    z[:4] = x[:4].roll(1, 0)
    torch.testing.assert_close(motion.codes(x).roll(1, 1), motion.codes(z))


def test_traffic_and_score_are_separate():
    path = Path(stream.__file__)
    raw = ast.parse(path.with_name("omni_v12_stream_world.py").read_text())
    raw.body = [n for n in raw.body if isinstance(n, ast.ClassDef) and n.name == "Lanes"]
    scope = dict(np=np)
    exec(compile(raw, "lanes", "exec"), scope)

    class World:
        terminateds = np.array([False, False])
        truncateds = np.array([False, False])

    class Dummy:
        steps = 0

        def issue(self, x, g, live):
            self.steps += 1
            assert x == "image" and g == "goal"
            return live

    w = World()
    d = Dummy()
    interface = scope["Lanes"](w, d, 2)
    infos = dict(pixels="image", goal="goal", secret="not an observation")
    assert interface.get_action(infos).all()
    w.terminateds[0] = True
    assert interface.get_action(infos).tolist() == [False, True]
    w.terminateds[:] = [False, True]
    interface.collect()
    assert interface.first.tolist() == [1, 2]


def test_reliability_thresholds_and_uninformative_windows():
    path = Path(stream.__file__)
    raw = ast.parse(path.with_name("omni_v12_motion_check.py").read_text())
    raw.body = [n for n in raw.body if isinstance(n, ast.FunctionDef) and n.name == "conservative"]
    scope = {}
    exec(compile(raw, "gate", "exec"), scope)
    select = scope["conservative"]
    same = torch.ones(4)
    assert gate.trust(same, same)
    assert not gate.trust(same, same * 1.4)
    assert select(same, torch.diag(same * 1.4)) == "world"
    assert select(same, torch.diag(same * 2.0)) == "world"
    assert select(same, torch.diag(same * 2.01)) == "flux"
    assert select(same, torch.diag(torch.tensor([1.0, 1.0, 4.0, 4.0]))) == "world"
    assert select(same * 0, torch.zeros(4, 4)) == "world"
    with pytest.raises(ValueError):
        gate.trust(same, same * torch.nan)


def test_each_predictor_in_each_episode_must_improve():
    v = torch.tensor([[[1.0, 1.0], [0.5, 0.6], [0.8, 0.7]]]).repeat(7, 1, 1)
    yes, _ = session.accept([v, v, v])
    assert yes == 1
    for idx in range(3):
        partial = [v.clone() for _ in range(3)]
        partial[idx][:, 1, 1] = 0.75
        answer, _ = session.accept(partial)
        assert answer == 0
