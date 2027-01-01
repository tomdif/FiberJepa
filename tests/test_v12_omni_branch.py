"""Test the branch sampling, matched offline control and single-goal API."""

import numpy as np
import pytest
import torch

pytest.importorskip("gymnasium")
from experiments.multimodal import omni_v12_branch_choice as test_call
from experiments.multimodal import omni_v12_branch_fit as train
from experiments.multimodal import omni_v12_paired_fit as paired
from experiments.multimodal import omni_v12_profile_direct as basis
from experiments.multimodal import omni_v12_sibling as sim


def test_four_alternatives_are_symmetric_and_have_disjoint_seeds():
    seeds = set()
    for t in sim.TASKS:
        for split in sim.SPLITS:
            for i in [0, 4, sim.SPLITS[split] - 1]:
                d = i % 8 + 1
                seed, pre, u = sim.tape(t, split, i, d)
                assert seed not in seeds
                seeds.add(seed)
                assert not np.any(pre[..., d:]) and not np.any(u[..., d:])
                assert pre.shape[0] <= 2 and pre.shape[1:] == (4, 8)
                assert u.shape == (4, 6, 4, 8) and abs(u).max() <= 1
                np.testing.assert_array_equal(u[::2], -u[1::2])
                np.testing.assert_array_equal(u, sim.tape(t, split, i, d)[2])


def test_centering_removes_only_within_set_offsets():
    torch.manual_seed(529)
    ys = torch.randn(16, 4, 8, requires_grad=True)
    shift = torch.randn(4, 4, 8).repeat_interleave(4, dim=0)
    y = train.center(ys, "relative")
    torch.testing.assert_close(train.center(ys + shift, "relative"), y)
    torch.testing.assert_close(train.center(ys, "absolute"), ys)
    y[:4].square().sum().backward()
    torch.testing.assert_close(ys.grad[:4].sum(0), torch.zeros(4, 8))
    assert ys.grad[4:].abs().sum() == 0 and ys.grad.abs().sum() > 0


def arrays():
    n = 36
    rgb = torch.arange(n * 11).view(n, 11, 1, 1, 1).expand(-1, -1, 1, 1, 3)
    cmds = rgb[:, :10, :, :, 0].expand(-1, -1, 4, 8).float()
    sizes = torch.full((9,), 4, dtype=torch.long)
    return rgb, cmds, torch.ones(n, 8), sizes.cumsum(0) - sizes, sizes


def test_full_replay_and_extra_windows_do_not_cross_boundaries():
    rgb, u, mask, starts, sizes = arrays()
    for i in range(12):
        torch.manual_seed(341 + i)
        for x, p, f, axes, valid, h in (
            train.draw(rgb, u, mask, starts, sizes),
            paired.resample(rgb, u, mask, starts[:4], sizes[:4], torch.Generator().manual_seed(i)),
        ):
            frames = x[:, :, 0, 0, 0]
            assert (frames // 11 == frames[:, 1:2] // 11).all()
            assert (frames[:, 1] // 44 == torch.arange(len(x)) // 8).all()
            assert (p[:, 0, 0] == frames[:, 0]).all()
            assert (f[:, 0, 0, 0] == frames[:, 1]).all()
            assert (frames[:, 3] - frames[:, 1] == h).all()
            assert (f[torch.arange(len(x)), h - 1, 0, 0] == frames[:, 3] - 1).all()
            assert (valid[frames[:, 1] == frames[:, 0]] == 0).all()


def test_branch_and_control_keep_identical_random_streams():
    rgb, u, mask, starts, sizes = arrays()
    bank = dict(
        context=rgb[:, :2],
        previous=u[:, 0],
        visible=torch.ones(36),
        axes=torch.full((36,), 5),
        goals=rgb[:, None, 1:7].expand(-1, 4, -1, -1, -1, -1),
        commands=u[:, None, :6].expand(-1, 4, -1, -1, -1),
    )
    torch.manual_seed(923)
    x, near, g, p, f, m, v, h = train.sample(bank, starts[:4], sizes[:4])
    expected = torch.rand(11)
    assert g.shape == (8, 4, 1, 1, 3) and f.shape == (8, 4, 6, 4, 8)
    assert (m.sum(1) == 5).all() and (g[:, 0, 0, 0, 0] - x[:, 0, 0, 0, 0] == h).all()
    torch.manual_seed(923)
    other = paired.resample(rgb, u, mask, starts[:4], sizes[:4], torch.Generator().manual_seed(13))
    torch.testing.assert_close(expected, torch.rand(11))
    torch.testing.assert_close(other[-1], h.repeat_interleave(4))


def test_replay_loss_matches_absolute_on_repeated_context():
    torch.manual_seed(245)
    model = train.policy.Model()
    images = torch.randint(256, (2, 10, 112, 112, 3), dtype=torch.uint8)
    context, near, goal = images[:, :2], images[:, 2:6], images[:, 6:]
    u = torch.rand(2, 4, 6, 4, 8)
    last, axes, valid, h = torch.rand(2, 4, 8), torch.ones(2, 8), torch.ones(2, 1), torch.tensor([3, 6])
    repeat = lambda x: x.repeat_interleave(4, dim=0)
    flat = torch.cat([repeat(context), near.flatten(0, 1)[:, None], goal.flatten(0, 1)[:, None]], 1)
    torch.manual_seed(447)
    y, diag = train.branch_loss(model, context, near, goal, last, u, axes, valid, h, "absolute")
    torch.manual_seed(447)
    z, other = paired.extra(
        model, flat, repeat(last), u.flatten(0, 1), repeat(axes), repeat(valid), repeat(h)
    )
    torch.testing.assert_close(y, z, atol=1.0e-5, rtol=1.0e-5)
    torch.testing.assert_close(diag, other, atol=1.0e-5, rtol=1.0e-5)
    z.backward()
    assert model.route[-1].weight.grad.abs().sum() > 0


def test_inference_independent_of_other_goals_and_hidden_history():
    torch.manual_seed(225)
    model = train.policy.Model().eval()
    x = torch.randint(256, (1, 2, 112, 112, 3), dtype=torch.uint8)
    goals = torch.randint(256, (1, 4, 112, 112, 3), dtype=torch.uint8)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.float)

    def act():
        return test_call.predict(model, x, goals, torch.randn(1, 4, 8), mask, torch.zeros(1, 1))

    a = act()
    goals[:, 1:] = 0
    x[:, 0] = 0
    b = act()
    torch.testing.assert_close(a[:, 0], b[:, 0])
    assert (a[..., 3:] == 0).all()
    assert (a[:, 1:] - b[:, 1:]).abs().sum() > 0


def test_profile_constant_and_mask():
    v = torch.full((3, 8, 4, 8), 0.125)
    co = train.policy.moments(v, torch.full((3,), 6))
    m = torch.ones((3, 8))
    m[:, 5:] = 0
    for kind in ["mean", "profile", "boost"]:
        pred = basis.command(co, m, kind)
        expected = 0.35 if kind == "boost" else 0.125
        torch.testing.assert_close(pred, expected * m[:, None].expand_as(pred))
