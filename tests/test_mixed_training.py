"""Predictive training with unequal schemas, repeated captions and masked channels."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from experiments.multimodal.objective import match
from fiber.multimodal import Config, FiberJEPA, Signal, encode_text
from fiber.multimodal.training import mixed as m


def tiny():
    torch.manual_seed(2116)
    return FiberJEPA(
        Config(
            width=48,
            heads=3,
            slots=4,
            depth=1,
            latent=32,
            decoder_depth=1,
            motion=True,
            response=True,
            stereo=True,
        )
    )


def examples():
    torch.manual_seed(379)
    rows = []

    def sensor(d):
        return Signal(torch.randn(1, d, 3))

    for i in range(6):
        word = "moving" if i in (0, 1) else "rest"
        text = m.Target("text", 0, Signal.now(encode_text([word])), word)
        joint = torch.randn(1, 1, 2 + i)
        joint[:, :, -1] = float("nan")
        physical = m.Target("state", 2, Signal(joint, channels=joint.isfinite()))
        rows.append(
            m.Example(
                {"state": sensor(1 + i), "touch": sensor(4)},
                [physical, text],
                torch.randn(1, 2, i + 1),
            )
        )
        rgb = Signal.now(torch.randint(0, 256, (1, 64, 64, 3), dtype=torch.uint8))
        shape = (1, 64, 64) if i % 2 else (1, 64, 64, 2)
        audio = Signal.now(torch.randint(0, 256, shape, dtype=torch.uint8))
        if i % 2:
            rows.append(m.Example({"wrist": rgb}, [m.Target("audio", 0, audio)]))
        else:
            rows.append(
                m.Example({"audio": audio, "action": sensor(3)}, [m.Target("wrist", 0, rgb)])
            )
    return rows


@pytest.mark.parametrize("tile", [1, 3, 19])
def test_exact_partition_and_gradient(tile):
    torch.manual_seed(308)
    x, y = [
        F.normalize(torch.randn(13, 24, dtype=torch.float64), dim=-1).requires_grad_()
        for _ in range(2)
    ]
    group = torch.arange(13) % 5
    dense = m._dense(x, y, group, 0.003)
    tied = m._Tiled.apply(x, y, group, 0.003, tile)
    torch.testing.assert_close(tied, dense, rtol=1e-11, atol=1e-11)
    for a, b in zip(
        torch.autograd.grad(tied, (x, y)), torch.autograd.grad(dense, (x, y)), strict=True
    ):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def test_repeated_positive_mass_and_unique_case():
    x = torch.tensor([[1.0, 0], [1.0, 0], [0, 1.0]])
    ids = torch.tensor([9, 9, 7])
    assert m._dense(x, x, ids, 0.02) < 1e-6
    assert m._dense(x, x, torch.arange(3), 0.02) > 0.4
    rows = examples()[::2]
    rows = [replace(q, targets=[q.targets[0]]) for q in rows]
    model = tiny()
    vals = m._encode(model, rows)
    got = m.mixed_loss(model, rows, numeric_weight=0)
    torch.testing.assert_close(
        got.loss, match(vals.prediction, vals.target)[0], atol=5e-6, rtol=1e-6
    )


def test_one_call_and_microbatch_replay():
    model = tiny()
    rows = examples()
    counts = []
    hooks = [
        m.register_forward_hook(lambda *unused: counts.append(1))
        for m in (model.encoder, model.decode[0])
    ]
    try:
        got = m.mixed_loss(model, rows)
    finally:
        for h in hooks:
            h.remove()
    assert len(counts) == 3
    got.loss.backward()
    named = dict(model.named_parameters())
    expected = {k: v.grad.clone() for k, v in named.items() if v.grad is not None}
    assert all(torch.isfinite(d).all() for d in expected.values())
    assert len(expected) > 50
    again = m.backward_mixed(model, rows, microbatch=5, tile=2)
    assert not again.loss.requires_grad
    for a, b in zip(got, again, strict=True):
        torch.testing.assert_close(a, b, rtol=5e-6, atol=5e-6)
    # Replay should add to the existing dense gradient.
    original = torch.cat([v.flatten() for v in expected.values()])
    delta = torch.cat([named[k].grad.flatten() for k in expected]) - 2 * original
    assert delta.norm() / original.norm() < 2e-5


def test_contexts_and_targets_have_no_shared_inputs():
    model = tiny()
    rows = examples()
    new = list(rows)
    t = rows[0].targets[0]
    changed = Signal(t.signal.values + 50, channels=t.signal.channels)
    new[0] = replace(rows[0], targets=[replace(t, signal=changed), rows[0].targets[1]])
    a = m._encode(model, rows)
    b = m._encode(model, new)
    assert torch.equal(a.prediction, b.prediction)
    assert torch.equal(a.physical, b.physical)
    assert not torch.equal(a.target[0], b.target[0])
    torch.testing.assert_close(a.target[1:], b.target[1:])
    x = m.mixed_loss(model, rows)
    y = m.mixed_loss(model, list(reversed(rows)))
    for i, j in zip(x, y, strict=True):
        torch.testing.assert_close(i, j)


def test_replay_only_pairs_and_freezing():
    model = tiny()
    model.numeric.requires_grad_(False)
    rows = examples()[1::2]
    value = m.backward_mixed(model, rows, tile=1, microbatch=2)
    assert value.numeric.item() == 0
    assert all(p.grad is None for p in model.numeric.parameters())
    assert model.encoder.key[1].weight.grad.norm() > 0


def test_reject_invalid_contexts_and_galleries():
    model = tiny()
    rows = examples()[::2]
    t = rows[0].targets[0]
    q = rows[0]
    for bad in (
        replace(q, targets=[replace(t, horizon=0)]),
        replace(q, targets=[replace(t, sensor="action")]),
        replace(q, targets=[t, t]),
        replace(
            q,
            history={
                "rgb": Signal.now(
                    torch.zeros((1, 64, 64, 3), dtype=torch.uint8), torch.zeros(1, dtype=torch.bool)
                )
            },
        ),
        replace(
            q, targets=[replace(t, signal=Signal(torch.ones(1, 2, 3), times=torch.tensor([-1, 1])))]
        ),
        replace(q, targets=[replace(t, identity=False)]),
    ):
        with pytest.raises(ValueError):
            m.mixed_loss(model, [bad, *rows[1:]])
    with pytest.raises(ValueError, match="distinct"):
        m.mixed_loss(model, rows[:2])
    with pytest.raises(ValueError, match="detached"):
        m.backward_mixed(model, [replace(q, plan=q.plan.requires_grad_()), *rows[1:]])
    with pytest.raises(ValueError, match="microbatch"):
        m.backward_mixed(model, rows, microbatch=0)
    with pytest.raises(ValueError, match="positive"):
        m.mixed_loss(model, rows, temperature=False)
