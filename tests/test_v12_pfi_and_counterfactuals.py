"""Control interfaces, leakage guards and counterfactual invariants."""

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.multimodal import omni_v12_droid_contest as contest
from experiments.multimodal import omni_v12_droid_triangle as triangle
from experiments.multimodal import omni_v12_droid_turnaround as turn
from experiments.multimodal import omni_v12_piper_clearance as clearance
from experiments.multimodal import omni_v12_piper_fork as fork

optional = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ["h5py", "hdf5plugin", "omegaconf"]),
    reason="requires benchmark readers",
)


@optional
def test_seed_sampling_matches_upstream():
    from experiments.multimodal import omni_v12_pfi_split as sampler

    ep = np.repeat(np.arange(25), 50)
    step = np.tile(np.arange(50), 25)
    eligible = np.where(step <= 24)[0]
    expected = np.sort(eligible[np.random.default_rng(68).choice(len(eligible) - 1, 50, replace=False)])
    assert np.array_equal(sampler.draw(ep, step, 25, 68), expected)
    assert eligible[-1] not in expected
    p = sampler.derange(68)
    x = 0
    for _ in range(49):
        x = int(p[x])
        assert x != 0
    assert p[x] == 0
    assert sampler.times("cube", "p10") == (25, 60, 10)
    assert sampler.times("pusht", "cross") == (50, 200, 0)
    assert sampler.times("pusht", "far") == (75, 150, 0)


@optional
def test_open_loop_and_early_prefix():
    from experiments.multimodal import omni_v12_pfi_eval as engine

    prefix = engine.noise(1, 10, 2)
    generator = np.random.default_rng(10001)
    upstream = np.stack(
        [generator.uniform(-np.ones((50, 2)), np.ones((50, 2))).astype("f") for _ in range(10)]
    )
    assert np.array_equal(prefix, upstream)
    calls = []
    actor = SimpleNamespace(
        reset=lambda x: calls.append(x), decide=lambda x: calls.append(x) or np.ones((25, 2), np.float32)
    )
    a = engine.Adapter(actor, prefix[:, 11], 25)
    for i in range(61):
        item = np.full((1, 1, 5, 5, 3), i, dtype=np.uint8)
        u = a.get_action({"pixels": item, "goal": item + 100, "qpos": object()})
        assert np.array_equal(u[0], prefix[i, 11] if i < 10 else np.ones(2))
        if i < 10:
            assert a.first is None and not calls
    assert [x[0, 0, 0] for x in calls] == [110, 10, 35, 60]
    a.reset()
    assert a.history == [] and a.initial is None


@optional
def test_different_episode_goal_preserves_start():
    from experiments.multimodal import omni_v12_pfi_eval as engine

    def original(_, ep, t, h):
        assert ep == [3, 7] and t == [9, 8] and h == 25
        x = np.arange(2 * 4 * 4 * 3).reshape(2, 4, 4, 3)
        return {"pixels": x, "a": np.array(ep)}, {"goal": x + 3, "target": np.array(t)}, ["first", "second"]

    hashes = []
    a, b, v = engine.pair_extract(original, 7, 8, hashes)(None, [3], [9], 25)
    assert v == ["first"] and list(a["a"]) == [3] and list(b["target"]) == [8]
    assert hashes == [engine.hash_pair(a["pixels"][0], b["goal"][0])]
    assert b["goal"][0, 0, 0, 0] == 51


@optional
def test_block_replacement_keeps_wrist_trace_and_hides_occlusions():
    from experiments.multimodal.omni_v12_pfi_independent import detach_block

    x = torch.zeros(4, 20, 20, 3, dtype=torch.uint8)
    x[:, 1:7, 1:7, 0] = 100
    x[3, 11:17, 11:17, 2] = 200
    ref = torch.zeros(2, 20, 20, 3, dtype=torch.uint8)
    ref[:, 11:17, 11:17, 0] = 110
    y = torch.arange(4 * 7).view(4, 7).float()
    z = torch.tensor([[1, 2, 0], [3, 4, 0]]).float()
    out, t, rate = detach_block(x, y, ref, z, torch.zeros_like(x[0]))
    assert rate.item() == 0.5 and torch.equal(out[2:], x[2:])
    assert torch.equal(out[0], out[1]) and torch.equal(out[0], ref[0])
    assert torch.equal(t[:, :3], y[:, :3]) and torch.equal(t[2:], y[2:])
    assert torch.equal(t[:2, 3:6], z[:1].expand(2, 3)) and not torch.any(t[:2, 6])


@optional
def test_carry_finite_and_bounded_at_extremes():
    from experiments.multimodal.omni_v12_pfi_carry import chart

    for held in [True, False]:
        for end in [np.zeros(3), np.array([13.0, -16.0, 11.0])]:
            w, b = np.zeros(3), np.array([-6.0, 3.0, 0.2])
            y = chart(w, b, end, held, np.zeros(2), np.zeros(3))
            assert y.shape == (25, 5) and abs(y).max() <= 1
            assert np.array_equal(b, [-6.0, 3.0, 0.2])
            if not held:
                assert np.any(y[:, 4] < 0)
            assert np.any(y[:, 4] > 0.5)


def test_counterfactual_arm_envelope_and_identity():
    plan = np.zeros((1600, 14))
    plan[:, 6] = np.interp(np.arange(len(plan)), [0, 250, 300, 900, 950, 1599], [1, 1, 0, 0, 1, 1])
    a = clearance.carry(plan, "raise")
    assert len(a) == len(plan) + 260 and np.array_equal(a[:301], plan[:301])
    assert abs(np.diff(a[:, 1])).max() < 0.001 and abs(a[:, 1].min() + 0.11) < 1e-8
    assert np.array_equal(a[-200:], plan[-200:])
    assert np.array_equal(clearance.carry(plan, "blend"), plan)


def test_terminal_foreground_direction():
    front = np.zeros((5, 120, 160, 3), dtype=np.uint8)
    wrist = front.copy()
    base = front[0].copy()
    front[-1, 80:95, 76:92, 0] = 120
    inside = fork.embedding(front, wrist, base)
    front[-1] = np.roll(front[-1], 40, axis=1)
    outside = fork.embedding(front, wrist, base)
    assert inside.shape == (20,) and fork.utility(inside) > fork.utility(outside)


def test_consistent_warp_and_path_reversal():
    u = torch.randn(8, 6, 7)
    assert torch.allclose(turn.reciprocal(turn.reciprocal(u)), u, atol=2e-6)
    x = torch.randn(4, 1, 18, 18, 3).expand(-1, 3, -1, -1, -1)
    b = triangle.reframe(x)
    assert torch.allclose(b[:, 0], b[:, 2])


def test_negatives_keep_current_image_fixed():
    z = torch.randn(16, 2, 5)
    a = torch.randn(16, 6, 7)

    def effect(x):
        assert torch.equal(x[:, :, :5], z[:, None, 0].expand(-1, 12, -1))
        assert torch.equal(x[:, 0, 5:], a.flatten(1))
        assert not torch.equal(x[:, 1, 5:], a.flatten(1))
        return x[:, :, :5]

    loss, pred = contest.score_changes(SimpleNamespace(forward_effect=effect), z, a)
    assert torch.equal(pred, z[:, 0]) and abs(float(loss) - np.log(12)) < 1e-5
