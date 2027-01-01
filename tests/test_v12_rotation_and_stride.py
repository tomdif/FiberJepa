"""Properties of camera-time isolation, body frames, motion priors and route construction."""

import numpy as np
import pytest
import torch

from experiments.multimodal import omni_v12_droid_external as video
from experiments.multimodal import omni_v12_orbit as body
from experiments.multimodal import omni_v12_square as square
from experiments.multimodal.omni_v12_invariant import far, world
from experiments.multimodal.omni_v12_polar import Harmonics


def spec():
    return dict(w=[-0.408248, -0.408248, 0.816497], threshold=32.0, background=[255.0] * 3)


def scene():
    image = torch.full((112, 112, 3), 255, dtype=torch.uint8)
    image[26:31, 81:86] = torch.tensor([60, 115, 245])
    image[48:55, 34:62] = torch.tensor([144, 161, 183])
    image[55:76, 44:52] = torch.tensor([144, 161, 183])
    return image


def test_square_rotates_actions_like_image_displacements():
    n = 13
    q = torch.zeros(8, 2, n, n, 1, dtype=torch.uint8)
    q[:, 0, 2, 5] = 1
    q[:, 1, 6, 8] = 1
    transformed = square.warp(q, torch.arange(8), square.permute(n, "cpu"))
    pts = torch.nonzero(transformed)[:, [3, 2]].view(8, 2, 2).float()
    assert torch.equal(pts[:, 1] - pts[:, 0], torch.tensor([3.0, 4.0]) @ square.matrices("cpu"))


def test_suppress_actuator_preserves_other_surface_and_original():
    x = scene()
    y = world(x[None], spec())[0]
    assert y.dtype == x.dtype
    assert torch.all(y[26:31, 81:86] == 255)
    assert torch.equal(y[47:76], x[47:76])
    assert not torch.equal(x, y)


def test_image_harmonics_turn_with_the_scene():
    encoder = Harmonics(spec())
    x = scene()
    obs = encoder(torch.stack([torch.rot90(x, k, (0, 1)) for k in range(4)]))
    R = square.matrices("cpu")[:4]
    for i in [0, 2]:
        expected = (obs[0, i : i + 2] - 55.5) @ R + 55.5
        torch.testing.assert_close(obs[:, i : i + 2], expected, atol=0.002, rtol=0.00001)
    torch.testing.assert_close(obs[:, 4:6], obs[0, 4:6] @ R, atol=0.002, rtol=0.00001)


def test_relative_motion_and_history_are_gauge_invariant():
    torch.manual_seed(14)
    x = torch.randn(4, 3, 2)
    y = torch.randn(4, 3, 2)
    h = torch.randn(4, 3, 2)
    x[:, 2] = torch.nn.functional.normalize(x[:, 2])
    y[:, 2] = torch.nn.functional.normalize(y[:, 2])
    a = torch.rand(4) * 6.28
    rot = torch.stack([a.cos(), -a.sin(), a.sin(), a.cos()], 1).view(4, 2, 2)
    shift = torch.tensor([[[19.0, 92.0], [19.0, 92.0], [0.0, 0.0]]])

    def encode(z, g, hist):
        z, g = z.flatten(1), g.flatten(1)
        r = body.basis(z)
        p = body.local(z, g, r)
        return body.current(p, body.rotate(hist, r)), body.target(p, torch.ones((4, 1)))

    before = encode(x, y, h)
    after = encode(x @ rot + shift, y @ rot + shift, h @ rot)
    for old, new in zip(before, after, strict=True):
        torch.testing.assert_close(old, new, atol=3e-5, rtol=1e-5)
    torch.testing.assert_close(body.rotate(body.rotate(h, rot), rot.transpose(1, 2)), h)


def test_replay_goal_and_history_stay_in_episode():
    lengths = np.array([39, 83, 61, 30])
    starts = np.cumsum(lengths) - lengths
    ids = np.repeat(np.arange(1, 5), lengths).astype(np.float32)
    rgb = ids[:, None]
    actions = ids[:, None].repeat(2, axis=1)
    batch = far(
        (rgb, actions), np.random.default_rng(3), None, 2048, "cpu", 75, 0.1, layout=(starts, lengths)
    )
    images, h, y, copy = batch
    assert torch.equal(y, copy)
    assert torch.all(images == images[:, :1])
    assert torch.all(y == images[:, :1])
    assert torch.all((h == 0) | (h == images[:, :1]))


def test_camera_retrieval_uses_separate_candidates():
    v = video.windows(118, 13)
    assert v == video.windows(118, 13)
    for row in v:
        assert len(row) == 6
        assert max(row) < 118 - 2 * video.mt.BLOCK and min(row) >= video.mt.GAP + video.mt.BLOCK
        assert min(np.diff(sorted(row))) >= video.mt.BLOCK
    with pytest.raises(ValueError):
        video.windows(14, 43)


def test_transport_of_commands_matches_vectorized_policy(monkeypatch):
    from experiments.multimodal import omni_v12_orbit_reference as adapter
    from experiments.multimodal.omni_v12_orbit_eval import Agent

    torch.manual_seed(30)
    monkeypatch.setattr(adapter, "read", lambda _: spec())
    model = adapter.LocalPolicy().eval()
    actor = Agent.__new__(Agent)
    actor.model = model.body
    actor.kind = "self"
    actor.commit = 3
    actor.encoder = Harmonics(spec())
    goal = scene().roll(6, 0).numpy()
    actor.reset(goal)
    h = torch.zeros(3, 3, 2)
    with torch.inference_mode():
        for k in range(4):
            rgb = scene().roll(k, 1).numpy()
            u = actor.decide(rgb)
            z = actor.encode(rgb).repeat(3, 1)
            batch = model.commands(z, actor.goal.repeat(3, 1), h)[:, :3].clamp(-1, 1)
            torch.testing.assert_close(batch[0], torch.from_numpy(u), atol=2e-6, rtol=1.0e-5)
            h = batch


def test_ground_code_functions_agree_on_textured_plane():
    from experiments.multimodal.omni_v12_ant_rhythm import Vision
    from experiments.multimodal.omni_v12_ant_stride import encode_ground

    row, col = np.indices((64, 64))
    x = np.stack([row + 65, col + 90, np.full_like(row, 120)], 2).astype("uint8")
    x[20:43, 22:42] = 10
    texture = dict(channel=2, mode=120, dynamic=[0, 1], slopes=[[1.0, 0.0], [0.0, 1.0]])
    np.testing.assert_allclose(
        encode_ground(torch.from_numpy(x)[None], texture)[0].numpy(), Vision(texture)(x)
    )


def test_lane_uses_observed_crossings():
    from experiments.multimodal.omni_v12_ant_lane import Route

    centers = np.array([[45.0, 45.0], [80.0, 45.0], [115.0, 45.0], [115.0, 80.0], [115.0, 115.0]])
    path = np.concatenate([np.linspace(a, b, 26) for a, b in zip(centers[:-1], centers[1:], strict=True)])
    rng = np.random.default_rng(9)
    pos = np.concatenate(
        [
            np.repeat(centers, 500, axis=0) + rng.normal(0, 0.9, (2500, 2)),
            np.tile(np.vstack([path, path[::-1]]), (6, 1)),
        ]
    )
    plan = Route(pos)
    plan.focus(centers[-1])
    waypoint, d = plan.guide(centers[0], 14.0)
    assert waypoint[0] > 50 and abs(waypoint[1] - centers[0, 1]) < 4
    assert 125 < d < 155
    assert plan.guide(centers[-1], 14.0)[1] == 0
