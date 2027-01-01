"""Checks for causal inputs, nested training splits, temporal order and the research loop."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.multimodal.omni_v12_cache import split_ids
from experiments.multimodal.omni_v12_control import batch
from experiments.multimodal.omni_v12_cycle import BASE, compare, propose
from experiments.multimodal.omni_v12_path import path_terms, sample
from experiments.multimodal.omni_v12_steer import correct, fit_map, reliability


def test_nested_split_and_manifest_exclusion():
    ids = list(range(5400))
    a = split_ids(ids, {5500})
    assert a == split_ids(ids, {5500})
    assert sorted(i for s in a.values() for i in s) == ids
    assert len(a["train"]) == 4400 and min(len(a[k]) for k in ("dev", "confirm")) == 256
    with pytest.raises(ValueError):
        split_ids(ids, {5000})


@pytest.mark.parametrize("packed", [False, True])
def test_path_and_standard_batches_use_identical_source_transitions(packed):
    lengths = np.array([201, 201, 201])
    frames = np.tile(np.arange(201)[None, :, None], (3, 1, 3))
    frames[:, :, 0] += np.arange(3)[:, None] * 1000
    actions = np.random.default_rng(101).normal(size=(3, 201, 5)).astype(np.float32)
    layout = None
    if packed:
        frames = frames.reshape(-1, 3)
        actions = actions.reshape(-1, 5)
        layout = (lengths.cumsum() - lengths, lengths)
    model = SimpleNamespace(chunk=6, history=3)
    x, h, y, desired = batch(
        (frames, actions), np.random.default_rng(10), model, 64, "cpu", 30, 0.5, layout=layout
    )
    obs, prev, path, gap = sample(frames, actions, layout, np.random.default_rng(10), "cpu", 64)
    assert (
        torch.equal(x, obs)
        and torch.equal(h, prev)
        and torch.equal(y, path[:, :6])
        and torch.equal(y, desired)
    )
    assert torch.equal(x[:, 2, 0] - x[:, 0, 0], gap)
    assert torch.all(x[:, 2, 0] // 1000 == x[:, 0, 0] // 1000)


def test_near_goal_targets_leave_future_dynamics_intact():
    frames = np.tile(np.arange(201)[None, :, None], (4, 1, 3))
    actions = np.ones((4, 200, 5), np.float32)
    m = SimpleNamespace(chunk=6, history=3)
    x, _, future, desired = batch(
        (frames, actions), np.random.default_rng(42), m, 64, "cpu", 30, 0, arrival=1.0
    )
    gap = x[:, 2, 0] - x[:, 0, 0]
    assert (gap < 6).all() and (future == 1).all()
    assert torch.equal(desired[:, :, 0].sum(1).long(), gap)


def test_signature_encodes_order_and_obeys_concatenation():
    a = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [2.0, 3.0], [22.0, 31.0]]])
    m = torch.tensor([[True, True, True, False]])
    d, w = path_terms(a, m)
    assert torch.equal(d, torch.tensor([[3.0, 4.0]]))
    alt = a[:, [2, 1, 0, 3]]
    dd, ww = path_terms(alt, m)
    torch.testing.assert_close(d, dd)
    torch.testing.assert_close(w, -ww)
    left, q = path_terms(a[:, :2], m[:, :2])
    right, r = path_terms(a[:, 2:], m[:, 2:])
    cross = left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0]
    torch.testing.assert_close(w, q + r + 0.5 * cross[:, None])
    _, loop = path_terms(
        torch.tensor([[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]]), torch.ones(1, 4, dtype=torch.bool)
    )
    assert loop.item() == 1


def test_metric_identifies_linear_channel_and_does_not_act_outside_local_region():
    t = torch.linspace(-1, 1, 100)
    x = torch.stack((t, t.square()), 1)
    u = x @ torch.tensor([[1.0, 0.0], [0.2, 2.0]])
    b = fit_map(x, u)
    assert (reliability(x @ b, u) > 0.99).all()
    p = torch.full((3, 2), 0.5)
    assert torch.equal(correct(p, x[0:1] * 100, b, torch.ones(2), 0.1, 0.8), p)
    assert torch.equal(correct(p, x[:1], b, torch.zeros(2), 1.0, 0.8), p)
    torch.testing.assert_close(correct(p, x[:1] * 0, b, torch.ones(2), 1.0, 1.0), torch.zeros_like(p))


def test_selection_uses_paired_resets_and_counts_losses():
    def rows(hits):
        return [dict(pair=i, reset_hash=str(i), solved=h > 0, hit=h, best_m=0.01) for i, h in enumerate(hits)]

    base = rows([23, 22, 0, 0, 0, 0])
    contender = rows([33, 20, 18, 22, 0, 32])
    r = compare(base, contender)
    assert r["selected"] and r["delta_50"] == 3 and r["delta_25"] == 1
    assert not compare(contender, base)["selected"]
    contender[1]["reset_hash"] = "wrong"
    with pytest.raises(ValueError):
        compare(base, contender)
    proposal = propose(base, BASE, [BASE])
    assert proposal["change"] == "cumulative"
    assert sum(v != proposal["config"][k] for k, v in BASE.items()) == 1


def test_phase_group_and_direction():
    from experiments.multimodal.omni_v12_phase import alignment, rotate

    initial = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [1.0, 0.0]]]])
    action = torch.tensor([[0.8, -0.6]])
    rates = torch.tensor([0.3, 0.8])
    target = rotate(initial, action[..., None] * rates)
    torch.testing.assert_close(rotate(target, -action[..., None] * rates), initial)
    assert alignment(initial, target, action, rates).abs().max() < 1e-8
    assert alignment(initial, target, -action, rates).min() > 0.01


def test_spatial_covariance_preserves_pairing_but_ignores_absolute_location():
    from experiments.multimodal.omni_v12_coherence import collect

    u = torch.zeros((1, 2, 4, 5))
    u[:, :, 1, 2] = 2.0
    paired = collect(u, True)
    torch.testing.assert_close(collect(u.roll((2, 2), (2, 3)), True), paired)
    torch.testing.assert_close(collect(u + 9, True), paired)
    v = u.clone()
    v[:, 1] = v[:, 1].roll(1, -1)
    assert (paired > 0).all() and (collect(v, True) < 0).all()
    torch.testing.assert_close(collect(u, False), collect(v, False))


def test_coherence_and_mean_have_equal_size_and_differentiable_dynamics():
    from experiments.multimodal.omni_v12_control import DirectJEPA, joint_loss

    n = []
    for visual in ("coherence", "mean"):
        torch.manual_seed(99)
        model = DirectJEPA(visual=visual)
        n.append(sum(p.numel() for p in model.parameters()))
        b = 3
        imgs = torch.randint(0, 256, (b, 3, 112, 112, 3), dtype=torch.uint8)
        cost, stats = joint_loss(model, imgs, torch.zeros((b, 3, 5)), torch.randn((b, 6, 5)))
        cost.backward()
        assert torch.isfinite(stats).all()
        assert model.encoder.local.features[0].weight.grad.abs().sum() > 0
        assert model.predict[0].weight.grad.abs().sum() > 0
    assert n[0] == n[1]


def test_piper_output_keeps_command_gaps_visible_and_omits_teacher_information():
    from experiments.multimodal.omni_v12_piper_record import commands, frame

    a = SimpleNamespace(
        joint_targets={"left": np.arange(6)}, gripper_targets={"right": 0.03}, metadata={"goal": 5}
    )
    values = commands(a)
    assert values.shape == (14,) and values[-1] == 0.03 and np.isnan(values[6:-1]).all()
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    rgb[::2, ::2, 1] = 100
    assert (frame(rgb) == np.array([0, 25, 0])).all()


def test_crossed_seed_uncertainty_preserves_repeated_tasks():
    from experiments.multimodal.omni_v12_replication import cluster_stats

    x = np.asarray([[1.0, 0, -1, 1], [1.0, 0, -1, 1], [1.0, 0, -1, 1]])
    result = cluster_stats(x)
    assert result["delta_pp"] == 25 and result["seed_sd_pp"] == 0
    assert result["ci_crossed_pp"] == result["ci_task_pp"]
    assert result["losses_by_fit"] == [1, 1, 1]
    with pytest.raises(ValueError):
        cluster_stats(x[:1])


def test_reference_policy_matches_single_independent_actors_and_reads_only_images():
    pytest.importorskip("cv2")
    from experiments.multimodal.omni_v12_control import DirectJEPA
    from experiments.multimodal.omni_v12_evaluate import VisualAgent
    from experiments.multimodal.omni_v12_reference import BatchActor

    class ImageOnly(dict):
        def __getitem__(self, key):
            assert key in ("pixels", "goal")
            return super().__getitem__(key)

    torch.manual_seed(556)
    m = DirectJEPA(visual="coherence").eval().to(memory_format=torch.channels_last)
    agents = [VisualAgent(m, "cpu") for _ in range(3)]
    gen = np.random.default_rng(847)
    imgs = lambda: gen.integers(0, 256, (3, 1, 224, 224, 3), dtype=np.uint8)
    goal = imgs()
    for i, agent in enumerate(agents):
        agent.reset(goal[i, -1])
    group = BatchActor(m)
    for step in range(7):
        rgb = imgs()
        if step % 3 == 0:
            plans = np.array([p.decide(rgb[i, -1]) for i, p in enumerate(agents)])
        pred = group.get_action(ImageOnly(goal=goal, pixels=rgb))
        np.testing.assert_allclose(pred, plans[:, step % 3], atol=3e-6)


def test_planar_map_recovers_rotation_with_clipped_axis():
    from experiments.multimodal.omni_v12_fixed import estimate_rotation

    tests = np.array([[1.0, 0], [-1, 0], [0, 1], [0, -1]])
    for theta in np.linspace(-np.pi, np.pi, 9):
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, s], [-s, c]])
        reply = (tests * np.array([0.1, 0.7])) @ rot
        np.testing.assert_allclose(estimate_rotation(tests, reply), rot, atol=1.0e-8)
    np.testing.assert_allclose(estimate_rotation(tests, tests * 0), np.eye(2))


def test_command_segments_end_at_closing_event():
    from experiments.multimodal.omni_v12_reach import closure_rows

    cmd = np.zeros((2, 100, 5))
    cmd[0, 30:48, 4] = 0.5
    cmd[1, 60:80, 4] = 0.5
    inds = closure_rows(cmd)
    assert set(inds[:, 0]) == {0, 1}
    assert np.all(inds[:, 1] < inds[:, 2])
    assert np.all(inds[:, 2] - inds[:, 1] <= 30)
    np.testing.assert_allclose(inds[:, 2], 30 + 30 * inds[:, 0], atol=2)
    with pytest.raises(ValueError):
        closure_rows(cmd * 0)


def test_two_ended_targets_are_within_each_replay_segment():
    from experiments.multimodal.omni_v12_bridge import sample, steps

    gap = torch.tensor([1, 6, 10, 30])
    start = torch.tensor([15, 20, 51, 99])
    x = steps(start, gap, 6)
    assert x.tolist() == [[15, 16, 15, 16], [20, 26, 20, 26], [51, 57, 55, 61], [99, 105, 123, 129]]
    sizes = torch.tensor([40, 49, 61])
    offsets = sizes.cumsum(0) - sizes
    s, g = sample(offsets, sizes, 1000, "cpu")
    assert torch.equal(s[:, 3] - s[:, 0], g)
    idx = torch.bucketize(s[:, 0].contiguous(), offsets, right=True) - 1
    assert torch.all(s[:, 0] - 3 >= offsets[idx])
    assert torch.all(s[:, 3] < offsets[idx] + sizes[idx])


def test_camera_motion_basis_is_equivariant_and_safe_at_rank_deficiency():
    from experiments.multimodal.omni_v12_droid_transport import mirror_masks, project

    cmd = torch.randn(2, 6, 16)
    old = torch.randn(2, 4, 16)
    old[0] = 0
    motion = torch.randn(2, 4, 16)
    masks = mirror_masks(torch.tensor([True, False]))
    out, drift, norm = project(cmd, old, motion)
    assert norm[0].sum() == 0 and torch.isfinite(drift).all()
    changed = project(cmd, old, motion * masks[:, None])[0]
    torch.testing.assert_close(changed, out * masks[:, None])
    torch.testing.assert_close(masks**2, torch.ones_like(masks))


def test_no_future_calibration_and_symmetric_candidates():
    from experiments.multimodal.omni_v12_droid_transport import panels, prepare_panel

    episodes = {k: (100 * k, 100 * k + 100) for k in range(7)}
    g = panels(episodes, list(episodes), torch.randn(700, 16), count=3)
    idx, refs, perm = prepare_panel(episodes, g, episodes)
    assert torch.all(refs + 4 <= idx[:, None] - 16)
    assert torch.all(perm.sort(dim=1).values == torch.arange(6))
    g[0]["ref_frame_indices"][0][0] = g[0]["frame_indices"][0] - 19
    with pytest.raises(ValueError):
        prepare_panel(episodes, g, episodes)


def test_speed_and_bias_bounds():
    from experiments.multimodal.omni_v12_compliance import cancel_bias, soft_gain

    assert soft_gain(-1) == 0.85 and np.isclose(soft_gain(2), 1.18)
    p = np.random.default_rng(3).normal(size=(6, 2))
    q = cancel_bias(p, np.ones_like(p) * 10, 0.0)
    assert np.all(np.linalg.norm(q - p, axis=-1) <= np.linalg.norm(p, axis=-1) * 0.500001)
    np.testing.assert_allclose(cancel_bias(p, p, 1.0), p)
