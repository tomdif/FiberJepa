"""Regression checks for frozen controller, fork and video controls."""

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.multimodal import omni_v12_recourse as future

bench = pytest.mark.skipif(
    any(importlib.util.find_spec(k) is None for k in ["h5py", "hdf5plugin", "omegaconf", "cv2"]),
    reason="requires benchmark replay readers",
)


@pytest.mark.parametrize("d", [1, 2, 5, 8])
def test_first_move_shared_across_anticipated_policies(d):
    mask = (torch.arange(8) < d).float()
    rng = torch.Generator().manual_seed(84)
    samples = torch.randn(16, 8, 4, 8, generator=rng).clamp(-1, 1) * mask
    last = samples[3, 0]
    roots, tails = future.pool(samples, last, mask, torch.randn(4, 2, 8, generator=rng))
    assert roots.shape == (32, 4, 8) and tails.shape == (32, 3, 4, 8)
    assert torch.equal(roots[:16], samples[:, 0]) and torch.equal(roots[-8:-4], -roots[-4:])
    assert roots[..., d:].count_nonzero() == tails[..., d:].count_nonzero() == 0 and roots.abs().max() <= 1
    corrections = tails.flip(0)
    assert torch.equal(future.continue_from(tails, corrections, "open"), tails)
    c = future.continue_from(tails, corrections, "feedback")
    bad = future.continue_from(tails, corrections, "permuted")
    torch.testing.assert_close((c - 0.25 * tails).roll(16, 0), bad - 0.25 * tails)


def test_recourse_full_inference_matches_first_flow_on_ties():
    def sample(ctx, mask, k, steps):
        return mask[:, None, None, None, :].expand(-1, k, 8, 4, -1) * 0.25

    def rollout(p, v, cmd, m):
        z = p[:, None].expand(-1, cmd.shape[1], -1, -1)
        return z, z, z

    mod = SimpleNamespace(
        flow=SimpleNamespace(encode_context=lambda *a: None, sample=sample),
        world=SimpleNamespace(step_twin=lambda p, v, u, m: (p, p), rollout_twin=rollout),
    )
    x = torch.ones(1, 5, 4)
    m = torch.ones(1, 8)
    for kind in future.KINDS:
        out, evt = future.predict(mod, x, x, x * 0, m, torch.zeros(1, 4, 8), 35, kind)
        assert torch.all(out == 0.25)
        if kind != "direct":
            assert evt["pick"] == 0 and len(evt["cost"]) == 2


@bench
def test_signed_interventions_and_conservative_guard():
    from experiments.multimodal import omni_v12_tempo as t

    u = torch.linspace(-1.0, 1.0, 256).view(8, 4, 8)
    m = (torch.arange(8) < 3).float()
    bank = t.propose(u, u[1], m)
    assert bank.shape == (3, 28, 2, 4, 8) and bank[..., 3:].count_nonzero() == 0
    assert torch.equal(bank[0, 0, 0], u[0] * m)
    assert torch.equal(bank[0, -16:-8, 0], -bank[0, -8:, 0])
    assert torch.equal(bank[0, :, 0], bank[2, :, 0])
    assert torch.equal(bank[2, :, 1], -bank[2, :, 0].flip(1))
    a = torch.ones(3, 28, 2, 6, 3)
    x = a[0, 0, 0].clone()
    b = a.clone()
    assert t.mobility(a).count_nonzero() == 0
    for kind in t.MODES[1:]:
        assert t.select((a, b), x, x * 0, kind)[0] == 0
    a[:, 2] *= 0.3
    assert t.select((a, b), x, x * 0, "split")[0] == 0
    b[:, 2] *= 0.8
    assert t.select((a, b), x, x * 0, "split")[0] == 2
    a[0, -10, 0, 1] += 1
    assert t.mobility(a).argmax() == 1


@bench
def test_parallel_policies_use_only_their_own_rgb_and_history():
    from experiments.multimodal import omni_v12_clean_flow as sim

    def roll(x, v, u, m):
        a = x[:, None] + v[:, None] * 0.7 + u.mean((-1, -2))[:, :, None, None]
        return (a, a, a * 1.01)

    model = SimpleNamespace(world=SimpleNamespace(rollout_twin=roll))
    rng = torch.Generator().manual_seed(91)
    args = [torch.randn(4, 5, 3, generator=rng) for _ in range(3)] + [
        torch.ones(4, 8),
        torch.randn(4, 4, 8, generator=rng),
        torch.randn(4, 8, 4, 8, generator=rng),
    ]
    for kind in sim.KINDS[1:]:
        batch = sim.recover(model, *args, kind)
        single = [sim.recover(model, *(x[i : i + 1] for x in args), kind) for i in range(4)]
        for whole, parts in zip(batch, zip(*single), strict=True):
            assert torch.equal(whole, torch.cat(parts))


@bench
def test_reserved_pairs_stay_in_their_group():
    from experiments.multimodal.omni_v12_tempo_sealed import Reserved

    dummy = SimpleNamespace(images=np.arange(384))
    with pytest.raises(AssertionError):
        Reserved.select(dummy, 63, "cross")
    with pytest.raises(AssertionError):
        Reserved.select(dummy, 192, "standard")
    for i in range(64, 192):
        j, x, g = Reserved.select(dummy, i, "cross")
        assert j != i and j // 16 == i // 16 and x[0] == i and g[0] == 192 + j


@bench
def test_video_direction_and_episode_exclusion():
    from experiments.multimodal import omni_v12_repvideo as rv

    ep = np.repeat([21, 33, 48], 32)
    pos = np.tile(np.arange(32), 3)
    rows, ids = rv.select(ep, pos)
    assert np.array_equal(ep[rows], ids) and np.array_equal(ep[rows + 15], ids)
    rng = torch.Generator().manual_seed(4)
    z = torch.randn(5, 10, generator=rng)
    v = torch.randn(5, 2, 10, generator=rng)
    ab = rv.b.geometry(z, v)
    ba = rv.b.geometry(z, v.flip(1))
    torch.testing.assert_close(ab[..., 0], -ba[..., 0])
    torch.testing.assert_close(ab[..., 1], ba[..., 1])
