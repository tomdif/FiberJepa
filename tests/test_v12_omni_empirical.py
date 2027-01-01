import numpy as np
import pytest
import torch

pytest.importorskip("gymnasium")
from experiments.multimodal import omni_v12_empirical_data as match
from experiments.multimodal import omni_v12_replayed_paths as paths


def test_distinct_empirical_future_donors_and_no_splicing():
    u = np.arange(15 * 10 * 4 * 3, dtype=np.float32).reshape(15, 10, 4, 3)
    for seed in range(12):
        ids, offsets, out = paths.draw(seed, u)
        assert len(set(ids)) == 4 and out.shape == (4, 6, 4, 8)
        assert np.all((0 <= offsets) & (offsets <= 4))
        for a, i, k in zip(out, ids, offsets, strict=True):
            np.testing.assert_array_equal(a[:, :, :3], u[i, k : k + 6])
            assert not a[:, :, 3:].any()


def test_collection_preserves_past_and_versioned_actions():
    rng = np.random.default_rng(14)
    bank = rng.uniform(-1.0, 1.0, (15, 10, 4, 4)).astype(np.float32)
    for t in paths.s.TASKS:
        for i in range(10):
            old, ctx, y = paths.s.tape(t, "train", i, 4)
            seed, p, u, indices, times = paths.tape(t, i, 4, bank)
            assert seed == old
            np.testing.assert_array_equal(p, ctx)
            assert not np.array_equal(y, u)
            assert np.array_equal(paths.tape(t, i, 4, bank)[2], u)


def test_matched_actions_and_images_follow_same_branch_indices():
    data = {"index": torch.tensor([0, 7, 9, 16]), "context": torch.arange(7)}
    for k in ("goals", "commands"):
        data[k] = torch.arange(16).view(4, 4)
        data["excited_" + k] = data[k] + 100
    for mode in ("empirical", "excited", "mixed"):
        bank = match.select(data, mode)
        assert not any(k.startswith("excited_") for k in bank)
        assert torch.equal(bank["goals"], bank["commands"])
        assert bank["context"] is data["context"]
        if mode == "mixed":
            torch.testing.assert_close(
                bank["goals"],
                torch.tensor([[0, 1, 100, 101], [4, 5, 106, 107], [8, 9, 110, 111], [12, 13, 112, 113]]),
            )
        else:
            assert torch.equal(bank["goals"], data[("excited_" if mode == "excited" else "") + "goals"])
    with pytest.raises(AssertionError):
        match.select(data, "other")
