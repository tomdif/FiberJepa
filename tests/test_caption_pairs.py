"""Mean and residual matching for two observations per underlying scene."""

import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from experiments.multimodal import caption_pairs as cp
from experiments.multimodal import objective, spoken_objective
from fiber.multimodal import Config, FiberJEPA, Signal, encode_text
from fiber.multimodal.training.pairs import components, direction


def test_energy_orientation_and_coincident_views():
    torch.manual_seed(777)
    x = F.normalize(torch.randn(8, 2, 91, dtype=torch.float64), dim=-1).requires_grad_()
    c, d = components(x)
    torch.testing.assert_close(c + d, x[:, 0])
    torch.testing.assert_close(c - d, x[:, 1])
    torch.testing.assert_close(c.square() + d.square(), x.square().mean(1))
    torch.testing.assert_close((c * d).sum(1), torch.zeros(8, dtype=x.dtype))
    assert torch.equal(direction(x.flip(1), deviation=True), -direction(x, deviation=True))
    t = x[:, 0:1].expand_as(x)
    residual = direction(t, deviation=True)
    assert torch.equal(residual, torch.zeros_like(residual))
    assert torch.isfinite(torch.autograd.grad(residual.sum(), x)[0]).all()


def test_draw_distinct_labels_and_owners():
    owner = np.repeat(np.arange(20), 5)
    words = np.arange(len(owner)) % 30
    a = cp.draw(owner, words, 24, 4)
    assert np.array_equal(a, cp.draw(owner, words, 24, 4))
    assert len(set(owner[a])) == 12 and len(set(words[a])) == 24
    assert np.all(owner[a[::2]] == owner[a[1::2]])
    with pytest.raises(ValueError):
        cp.draw(owner, owner, 12, 3)
    with pytest.raises(ValueError):
        cp.draw(owner, words, 1, 3)


def test_group_cross_entropy_against_explicit_labels():
    torch.manual_seed(284)
    x, y = [F.normalize(torch.randn(12, 36), dim=-1) for _ in range(2)]
    labels = torch.arange(12) // 2
    target = (labels[:, None] == labels[None, :]).float() * 0.5
    s = x @ y.T
    logits = s / objective.TEMPERATURE
    ce = 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
    correct = (target * s).sum(1).mean()
    expected = (
        ce
        - math.log(2)
        + 0.25 * (1 - correct)
        + 0.1 * (objective.penalty(x) + objective.penalty(y))
    )
    torch.testing.assert_close(cp.match(x, y, True)[0], expected)
    torch.testing.assert_close(cp.match(x, y, False)[0], objective.match(x, y)[0])


@pytest.mark.parametrize("mode", cp.MODES)
def test_no_order_shortcut_or_extra_model(mode):
    torch.manual_seed(5704)
    net = FiberJEPA(Config(width=48, depth=1, slots=4, heads=3, latent=32, decoder_depth=1))
    x = {
        "audio": torch.randint(0, 256, (6, 64, 64), dtype=torch.uint8),
        "rgb": torch.randint(0, 256, (6, 64, 64, 3), dtype=torch.uint8),
        "text": encode_text(["go", "stay", "jump", "sit", "take", "put"]),
    }
    a = {k: Signal.now(v) for k, v in x.items()}
    b = {k: Signal.now(v[[1, 0, 2, 3, 5, 4]]) for k, v in x.items()}
    for omit in x:
        val, info = cp.batch(net, a, omit, mode)
        other = cp.batch(net, b, omit, mode)[0]
        torch.testing.assert_close(val, other, rtol=1e-5, atol=1e-5)
        assert ("deviation_hit" in info) == (mode == "fiber")
        if mode == "single":
            torch.testing.assert_close(val, spoken_objective.batch(net, a, omit=omit)[0])
    val.backward()
    assert torch.isfinite(net.encoder.key[1].weight.grad).all()
    assert net.project[-1].weight.grad.norm() > 0


def test_held_controls_and_exposure_hash():
    from experiments.multimodal import pair_report as study

    datum = dict(n=5123, units=1024, ci95=[0.01, 3.0])
    reference = {study.PHOTO: datum, study.WRITING: dict(datum, ci95=[-0.98, 0.1])}
    comparisons = {
        "fiber_vs_single": {"recordings": reference},
        "fiber_vs_weighted": {"recordings": {study.PHOTO: dict(datum)}},
    }
    assert study.decision(comparisons)["passed"]
    reference[study.WRITING]["ci95"][0] = -1.0
    assert not study.decision(comparisons)["passed"]
    reference[study.WRITING]["ci95"][0] = -0.99
    comparisons["fiber_vs_weighted"]["recordings"][study.PHOTO]["ci95"] = [0.0, 1.0]
    assert not study.decision(comparisons)["passed"]
    r = dict(
        rows="f" * 64,
        base=1.0,
        image_term=1.0,
        sentence_term=2.0,
        loss=2.0,
        center_hit=0.4,
        deviation_hit=0.91,
    )
    study.validate("fiber", [r])
    with pytest.raises(ValueError, match="Weighting"):
        study.validate("fiber", [dict(r, loss=1.0)])
    with pytest.raises(ValueError, match="objective"):
        study.validate("center", [r])
    with pytest.raises(ValueError, match="digest"):
        study.validate("fiber", [dict(r, rows="missing")])
