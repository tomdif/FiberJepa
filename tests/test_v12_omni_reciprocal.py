import pytest
import torch

from experiments.multimodal import omni_v12_reciprocal as basis
from experiments.multimodal import omni_v12_relative_scale as combine


def test_scaled_options_share_one_decision():
    q = torch.randn(9, 6, dtype=torch.float64)
    p = combine.relative(q)
    torch.testing.assert_close(p, combine.relative(2.7 * q - 0.21))
    order = torch.randperm(6)
    torch.testing.assert_close(p[:, order], combine.relative(q[:, order]))
    assert torch.equal(combine.relative(torch.ones_like(q)), torch.zeros_like(q))
    trust = torch.arange(9) % 2 == 0
    result = combine.decide(q, -q, torch.ones_like(q), trust)
    assert torch.equal(q[trust], result["guard"][trust])
    assert torch.equal(result["guard"][~trust], result["paired"][~trust])
    with pytest.raises(ValueError):
        combine.relative(torch.full_like(q, torch.nan))
    with pytest.raises(ValueError):
        combine.decide(q, q[:2], q, trust)


def test_retract_both_orientation_classes():
    for d in (2, 5, 8):
        eye = torch.eye(d)
        a = basis.polar(torch.randn(2, d, d))
        b = basis.update(a, torch.randn_like(a), 0.6)
        torch.testing.assert_close(a @ a.mT, eye.expand_as(a), atol=2.0e-5, rtol=1.0e-5)
        torch.testing.assert_close(b @ b.mT, eye.expand_as(a), atol=2.0e-5, rtol=1.0e-5)
        torch.testing.assert_close(torch.linalg.det(a), torch.linalg.det(b))


def test_validation_can_only_veto():
    train = torch.ones(6, 4, 2)
    train[1] *= 0.7
    train[2] *= 0.25
    support = train.clone()
    support[4] *= 0.1
    choice, log = basis.choose([train, train, support])
    assert choice == log["proposal"] == 2
    support[2, :, 1] = 0.96
    choice, log = basis.choose([train, train, support])
    assert log["proposal"] == 2 and choice == 0
    choice, _ = basis.choose([train, train, torch.ones_like(train)])
    assert choice == 0


def test_refuse_short_histories():
    m, info = basis.infer(None, None, [[], [1], [2]], 5)
    assert info["pick"] == 0 and torch.equal(m, torch.eye(5))


class Simple:
    def step_twin(self, state, velocity, u, mask):
        z = state + (u * mask[:, None]).mean(1)[:, None]
        return z, z


def test_calibrate_rotation_from_ordinary_history():
    g = torch.Generator().manual_seed(955)
    v = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
    histories = []
    for _ in range(3):
        seq = []
        for j in range(8):
            x = torch.nn.functional.layer_norm(torch.randn(1, 4, 8, generator=g), (8,))
            command = 0.35 * torch.randn(1, 2, generator=g).expand(4, -1)
            change = torch.nn.functional.pad(command.mean(0) @ v, (0, 6))
            y = torch.nn.functional.layer_norm(x + change, (8,))
            seq.append((x, x, y, command))
        histories.append(seq)
    estimate, info = basis.infer(Simple(), Simple(), histories, 2)
    assert info["pick"] != 0
    torch.testing.assert_close(estimate, v, atol=0.1, rtol=0.03)
