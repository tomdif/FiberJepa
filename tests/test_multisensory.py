"""Test measured audio, wrist force and spoken-command interventions independently."""

import numpy as np
import pytest
import torch

from experiments.multimodal import contact_data, speech_control, speech_world, stereo_data
from experiments.multimodal.objective import masks
from fiber.multimodal import Config, FiberJEPA, Signal, StereoFeatures, encode_text


def test_preceding_interval_force_is_causal():
    rng = np.random.default_rng(1)
    raw = rng.normal(size=(11, 4, 6))
    valid = np.array([1, 0, 4, 3, 1, 4, 0, 3, 2, 3, 1])
    raw[0, 1:] = np.nan
    measurements, ok = contact_data.previous_force(raw, valid)
    np.testing.assert_allclose(measurements[1], raw[0, 0], rtol=1e-6)
    assert not ok[0] and not ok[2] and ok[3]
    np.testing.assert_allclose(measurements[4], raw[3, :3].mean(0), rtol=1e-6)
    raw[5:] = 1200.0
    changed, _ = contact_data.previous_force(raw, valid)
    np.testing.assert_array_equal(measurements[:6], changed[:6])
    with pytest.raises(ValueError):
        contact_data.previous_force(raw, valid + 1)


def test_mic_channels_and_padding():
    net = StereoFeatures()
    x = torch.randn(4, 2, 19200) * 0.004
    features = net(x)
    swapped = net(x.flip(1))
    assert features.shape == (4, 64, 64, 2)
    torch.testing.assert_close(features[..., 0], swapped[..., 0], atol=1, rtol=0)
    torch.testing.assert_close(
        features[:, :41, :, 1].flip(1), swapped[:, :41, :, 1], atol=1, rtol=0
    )
    assert (features[..., 1] != swapped[..., 1]).float().mean() > 0.4
    no_signal = net(torch.zeros_like(x))
    assert torch.isfinite(no_signal).all()
    with pytest.raises(ValueError):
        net(x[:, :1])


def test_audio_never_hears_the_future():
    raw = np.random.default_rng(13).normal(size=(24, 2, 2400)).astype(np.float32)
    idx = np.arange(0, 24, 4)
    encoder = StereoFeatures()
    a = stereo_data.encode_audio(raw, idx, encoder)
    raw[12:] = 0.0
    b = stereo_data.encode_audio(raw, idx, encoder)
    np.testing.assert_array_equal(a[:4], b[:4])
    assert np.any(a[4:] != b[4:]) and not a[:2].any()


def test_mono_and_stereo_use_same_weights():
    model = FiberJEPA(Config(width=48, heads=2, depth=1, stereo=True, motion=True))
    one = torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8)
    joined = torch.stack([one, torch.full_like(one, 128)], -1)
    mono = model.target({"audio": Signal.now(one)})
    both = model.target({"audio": Signal.now(joined)})
    torch.testing.assert_close(mono, both)
    with pytest.raises(ValueError):
        FiberJEPA().observe({"audio": Signal.now(joined)})
    ctx = {
        "audio": Signal.now(joined),
        "rgb": Signal.now(torch.zeros(3, 64, 64, 3, dtype=torch.uint8)),
        "state": Signal.now(torch.randn(3, 10)),
    }
    result = model(ctx, [("state", 8), ("rgb", 8)])
    assert result.values.shape == (3, 2, 16)
    result.latent.sum().backward()
    assert torch.isfinite(model.encoder.sensors.audio.stem[0].weight.grad).all()


def test_dropout_never_restores_unavailable_samples():
    available = torch.tensor([[False, True], [False, False]])
    audio = Signal(torch.zeros(2, 2, 64, 64, 2, dtype=torch.uint8), present=available)
    signals = masks(
        {"audio": audio, "state": Signal.now(torch.randn(2, 3))}, torch.ones(2, 6), cold=True
    )
    assert torch.equal(signals["audio"].present, available)


def test_official_sound_holdout_and_contact_splits():
    from pathlib import Path

    from experiments.multimodal.cria import catalog

    splits = stereo_data.groups()
    assert [len(splits[k]) for k in ("train", "dev", "test")] == [247, 32, 32]
    for i, (n, seed) in enumerate(zip(stereo_data.TRAJECTORIES, (42, 15, 42, 44), strict=True)):
        held = np.random.default_rng(seed).choice(n, round(n * 0.1), replace=False)
        assert set(held) == {ep for task, ep in splits["test"] if task == i}
    contact = contact_data.groups(catalog(Path("sources")))
    assert len(set().union(*[set(rows) for rows in contact.values()])) == 2852
    future = {k for k, _ in contact["novel_contact"]}
    assert len(future) == 5 and future.isdisjoint({k for k, _ in contact["train"]})


def test_crossed_voice_interventions():
    grid = speech_world.design("dev")
    assert len(grid) == 64
    assert len(speech_world.design("test")) == 256
    assert all(
        len([r for r in grid if r[0] == a and r[1] == s]) == 16 for a in range(2) for s in (-1, 1)
    )
    model = FiberJEPA(Config(width=48, heads=2, depth=1, slots=6, motion=True, stereo=True))
    programs = torch.from_numpy(speech_world.programs())[None].repeat(8, 1, 1, 1)
    state = torch.randn(2, 2).repeat_interleave(4, 0)
    pics = torch.randint(0, 256, (4, 64, 64, 3), dtype=torch.uint8).repeat_interleave(2, 0)
    sound = (
        torch.randint(0, 256, (2, 2, 64, 64), dtype=torch.uint8)
        .repeat(1, 2, 1, 1)
        .reshape(8, 64, 64)
    )
    words = model.target({"text": Signal.now(encode_text(["left", "right", "up", "down"]))})
    with torch.no_grad():
        _, scores = speech_control.policy(
            model, pics, state, sound, programs, words.repeat(2, 1), words
        )
    assert set(scores) == set(speech_control.METHODS)
    blind = scores["without_camera"].view(2, 2, 2, 8)
    torch.testing.assert_close(blind[:, 0], blind[:, 1])
    silent = scores["without_voice"].view(2, 2, 2, 8)
    torch.testing.assert_close(silent[:, :, 0], silent[:, :, 1])
    torch.testing.assert_close(scores["mean_only"][:, ::2], scores["mean_only"][:, 1::2])
