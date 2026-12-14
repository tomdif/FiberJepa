"""Agreement depends on the observation set without seeing the rest of the batch."""

import numpy as np
import pytest
import torch

from experiments.multimodal import agreement_data as data
from fiber.multimodal import Config, FiberJEPA, Signal
from fiberjepa.agreement import AgreementHead, Evidence, describe, edges


@pytest.fixture
def scene():
    g = torch.Generator().manual_seed(4612)
    return {
        name: Signal(torch.randn(4, 3, 2, generator=g)) for name in ("state", "touch", "action")
    }


@pytest.fixture
def model():
    return FiberJEPA(Config(width=48, heads=2, depth=1, slots=4, latent=16)).eval()


def test_batch_order_and_input_order(model, scene):
    head = AgreementHead()
    result = head.assess(model, dict(reversed(list(scene.items()))))
    assert result.labels == ("consistent", "state", "touch", "action")
    individual = head.assess(model, {k: Signal(v.values[1:2]) for k, v in scene.items()})
    torch.testing.assert_close(result.probabilities[1], individual.probabilities[0])
    e = describe(model, scene)
    permutation = torch.tensor([2, 0, 1])
    x = Evidence(e.kinds[permutation], e.vectors[:, permutation], e.visible[:, permutation])
    original = head(e)
    reordered = head(x)
    torch.testing.assert_close(original[:, 1:][:, permutation], reordered[:, 1:])


def test_missing_stream_is_omission(model, scene):
    head = AgreementHead()
    sparse = Signal(
        torch.full((4, 1, 64, 64, 3), 255, dtype=torch.uint8), torch.zeros(4, 1, dtype=torch.bool)
    )
    x = head.assess(model, scene)
    y = head.assess(model, {"rgb": sparse, **scene})
    assert y.labels[1] == "rgb" and not y.probabilities[:, 1].any()
    torch.testing.assert_close(x.probabilities, y.probabilities[:, [0, 2, 3, 4]])
    with pytest.raises(ValueError, match="three"):
        head.assess(model, {"rgb": sparse, "touch": scene["touch"], "state": scene["state"]})
    with pytest.raises(ValueError, match="Future"):
        describe(model, {"state": Signal(scene["state"].values, times=torch.arange(3))})


def test_swapped_features_equal_fresh_reevaluation(model, scene):
    existing = describe(model, scene)
    swaps = data.interferences(existing)
    assert swaps.shape == (4, 4, 3, 3, 12)
    for i, name in enumerate(scene, 1):
        replacement = Signal(scene[name].values[[1, 0, 3, 2]])
        actual = edges(describe(model, {**scene, name: replacement}))
        torch.testing.assert_close(actual, swaps[:, i])
    assert not existing.vectors.requires_grad


def test_direct_control_cannot_access_predictions(model, scene):
    head = AgreementHead(direct=True)
    e = describe(model, scene)
    other = e.vectors.clone()
    other[:, :, 1:] = torch.randn_like(other[:, :, 1:])
    torch.testing.assert_close(head(e), head(e._replace(vectors=other)))


def test_pairing_disjoint_and_at_similar_progress():
    ep = np.repeat(np.arange(21), 16)
    y = ep % 3
    ids = data.pairing("libero", "dev", ep, y)
    assert ids.shape == (10, 4, 2)
    assigned = ep[ids]
    assert np.unique(assigned[:, 0, :]).size == 20
    assert (y[ids[:, :, 0]] != y[ids[:, :, 1]]).all()
    assert np.array_equal(ids[:, :, 0] % 16, ids[:, :, 1] % 16)
    assert np.array_equal(ids, data.pairing("libero", "dev", ep, y))
    with pytest.raises(ValueError, match="Identical"):
        data.pairing("libero", "dev", ep, y * 0)
    assert not (ep[data.pairing("shear", "test", ep)] % 2).any()


def test_within_task_pairs():
    ep = np.array([1001, 1002, 2003, 2004, 3005, 3006])
    paired = ep[data.pairing("soundact", "dev", ep, within=True)]
    assert (paired[:, :, 0] // 1000 == paired[:, :, 1] // 1000).all()
    assert (paired[:, :, 0] != paired[:, :, 1]).all()
