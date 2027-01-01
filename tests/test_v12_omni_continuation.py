"""Tests for task-agnostic controls and the paired simulation boundary."""

import importlib.util

import numpy as np
import pytest
import torch

from experiments.multimodal import omni_v12_continuation as rule

bench = pytest.mark.skipif(
    any(importlib.util.find_spec(k) is None for k in ["h5py", "hdf5plugin", "omegaconf"]),
    reason="requires benchmark replay readers",
)


@pytest.mark.parametrize("horizon", [2, 6, 8])
def test_persistence_candidates_and_control_symmetry(horizon):
    gen = torch.Generator().manual_seed(6158)
    bank = torch.rand(24, horizon, 4, 8, generator=gen) * 2 - 1
    original = bank.clone()
    nominal, coast, retreat = rule.branches(bank)
    assert torch.equal(nominal, bank)
    assert torch.equal(coast[:, 0], bank[:, 0]) and not coast[:, 1:].any()
    assert torch.equal(retreat[:, 0], bank[:, 0]) and not retreat[:, 2:].any()
    assert torch.equal(retreat[:, 1], -bank[:, 0].flip(1))
    perm = torch.randperm(8, generator=gen)
    sign = torch.tensor([-1.0, 1.0] * 4)
    assert torch.equal(rule.branches(bank[..., perm] * sign), rule.branches(bank)[..., perm] * sign)
    assert torch.equal(original, bank)


def test_preserve_nominal_and_require_counterfactual_margin():
    errors = torch.ones(3, 5, 4)
    incumbent = torch.tensor(0)
    pick, _, _ = rule.rerank(errors, incumbent)
    assert pick == incumbent
    # A much better interruption score cannot pay for excess nominal cost.
    errors[1:, 1] = 0.1
    errors[0, 1] = 1.013
    errors[1:, 2] = 0.971
    errors[0, 2] = 0.01
    pick, _, _ = rule.rerank(errors, incumbent)
    assert pick == incumbent
    errors[0, 3] = 1.011
    errors[1:, 3] = 0.96
    pick, _, _ = rule.rerank(errors, incumbent)
    assert pick == 3
    order = torch.tensor([3, 1, 4, 2, 0])
    pick, _, _ = rule.rerank(errors[:, order], torch.tensor(4))
    assert order[pick] == 3


@bench
def test_matched_frames_only_after_identical_history():
    from experiments.multimodal.omni_v12_matched import CommonFrames

    class Sim:
        def reset(self):
            self.value = 0

        def step(self, v):
            self.value += int(v[0])

        def render(self):
            return np.full((20, 20, 3), self.value, dtype=np.uint8)

    env = CommonFrames(Sim())
    env.reset()
    env.step([1.0, 0.0])
    x = env.render()
    env.reset()
    env.step([1.0, 0.0])
    assert np.array_equal(env.render(), x) and env.hits == 1
    env.reset()
    env.step([2.0, 0.0])
    assert not np.array_equal(env.render(), x) and env.hits == 1
    env.env.value = 8
    with pytest.raises(AssertionError):
        env.render()


@bench
@pytest.mark.parametrize("rectangular", [True, False])
def test_multistep_rows_stay_in_approved_episode(rectangular):
    from experiments.multimodal.omni_v12_trajectory import draw

    lengths = np.array([26, 26, 26, 26] if rectangular else [27, 29, 33, 35])
    offsets = np.r_[0, lengths.cumsum()[:-1]]
    ids = np.repeat(np.arange(1, 5), lengths)
    x = np.tile(ids[:, None, None, None], (1, 2, 2, 3)).astype(np.uint8)
    u = np.tile(ids[:, None], (1, 2)).astype(np.float32)
    if rectangular:
        x = x.reshape(4, 26, 2, 2, 3)
        u = u.reshape(4, 26, 2)[:, :25]
    pool = ((x, u), (offsets, lengths), np.array([1, 3]))
    a, b = draw(pool, np.random.default_rng(223), 512)
    chosen = a[:, 0, 0, 0, 0].float()
    assert a.shape == (512, 6, 2, 2, 3) and b.shape == (512, 30, 5)
    assert set(chosen.tolist()) == {2.0, 4.0}
    assert torch.all(a == chosen[:, None, None, None, None])
    assert torch.all(b[:, 5:, :2] == chosen[:, None, None])
    assert not b[:, :, 2:].any()
    if rectangular:
        assert not b[:, :5].any()
