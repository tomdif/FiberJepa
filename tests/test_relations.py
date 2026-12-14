"""The check must give the same answer for a real and a simulated change."""

import pytest
import torch

from experiments.multimodal import agreement_data, relation_fit
from fiber.multimodal import Config, FiberJEPA, Signal
from fiber.multimodal.signals import CHANNELS
from fiberjepa import agreement, relations


@pytest.fixture
def pack():
    rng = torch.Generator().manual_seed(97542)
    model = FiberJEPA(Config(width=48, heads=2, depth=1, slots=4, latent=16)).eval()
    inputs = {k: Signal(torch.randn(4, 3, 2, generator=rng)) for k in ("state", "touch", "action")}
    e = agreement.describe(model, inputs)
    panel = agreement_data.Panel(agreement_data.interferences(e), {}, tuple(inputs))
    return model, inputs, relation_fit.Collection(panel, relations.nodes(e, inputs))


def test_differences_require_two_available_times():
    val = torch.tensor([[[1.0, 0.0], [4.0, torch.nan], [5.0, 2.0]]])
    obj = Signal(val, times=torch.tensor([-1.0, 0.0, 0.0]), channels=val.isfinite())
    x = relations.traces({"state": obj}, val).view(3, 3, CHANNELS)
    torch.testing.assert_close(x[:, 2, 0], torch.tensor([0.0, 3.0, 0.0]))
    assert torch.isfinite(x).all() and not x[:, 2, 1].any()
    torch.testing.assert_close(x[:, 1, 1], torch.tensor([1.0, 0.0, 1.0]))
    with pytest.raises(ValueError, match="Future"):
        relations.traces({"state": Signal(val.nan_to_num(), times=torch.arange(3))}, val)
    short = relations.traces({"state": Signal.now(val[:, 0])}, val)
    assert not short.reshape(3, -1)[:2].any()


def test_order_and_hidden_inputs(pack):
    model, inputs, (panel, nodes) = pack
    net = relations.RelationHead(16, "history")
    p = net.assess(model, inputs).probabilities
    extra = Signal(torch.full((4, 1, 3), torch.nan), torch.zeros(4, 1, dtype=torch.bool))
    absent = Signal(torch.zeros(4, 1, 64, 64, 3, dtype=torch.uint8), extra.present)
    more = net.assess(model, {"rgb": absent, **inputs})
    assert not more.probabilities[:, 1].any()
    torch.testing.assert_close(p, more.probabilities[:, [0, 2, 3, 4]])
    with pytest.raises(ValueError, match="three"):
        net.assess(model, {**inputs, "touch": extra})
    order = torch.tensor([2, 0, 1])
    other = relations.Nodes(*(t[:, order] for t in nodes[:3]), nodes.kinds[order])
    pairs = panel.features[:, 0][:, order][:, :, order]
    logits, _ = net(other, pairs)
    torch.testing.assert_close(p[:, 1:][:, order], logits.softmax(1)[:, 1:])
    alone = net.assess(model, {k: Signal(s.values[1:2]) for k, s in inputs.items()})
    torch.testing.assert_close(p[1], alone.probabilities[0])


def test_training_switches_and_eval_switches_agree(pack):
    model, inputs, dataset = pack
    head = relations.RelationHead(16, "history")
    rows = torch.tensor([2, 0, 3, 1])
    for i, sensor in enumerate(inputs, 1):
        y = torch.full_like(rows, i)
        obj, pairs, flag = relation_fit.batch(dataset, rows, y)
        assert flag[:, i - 1].all() and flag.sum() == 4
        changed = {k: Signal(x.values[rows ^ int(sensor == k)]) for k, x in inputs.items()}
        expected = head.assess(model, changed)
        score, _ = head(obj, pairs)
        torch.testing.assert_close(score.softmax(-1), expected.probabilities)
    cost, _, _ = relation_fit.objective(head, dataset, rows, torch.arange(4))
    cost.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())


@pytest.mark.parametrize("mode", ["roles", "latent"])
def test_unused_inputs_do_not_leak(mode, pack):
    _, _, (panel, nodes) = pack
    head = relations.RelationHead(16, mode)
    unseen = nodes._replace(raw=torch.full_like(nodes.raw, torch.nan))
    if mode == "roles":
        unseen = unseen._replace(latent=torch.full_like(nodes.latent, torch.nan))
    torch.testing.assert_close(
        head(nodes, panel.features[:, 0]), head(unseen, panel.features[:, 0])
    )
