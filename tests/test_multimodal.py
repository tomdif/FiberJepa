"""Contracts for the multimodal encoder, causal queries and intervention controls."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.multimodal import evaluate, objective, shear, streams, train
from experiments.multimodal.robot_data import valid_rows
from fiber.multimodal import (
    Config,
    FiberJEPA,
    Signal,
    SpeechFeatures,
    basis,
    encode_text,
    fibers,
    load_checkpoint,
)
from fiber.multimodal.signals import CHANNELS, parse


@pytest.fixture
def model():
    return FiberJEPA(Config(width=48, heads=2, depth=1, decoder_depth=2, slots=5, latent=24)).eval()


def image(n=4):
    return torch.randint(0, 256, (n, 64, 64, 3), dtype=torch.uint8)


def same(a, b):
    assert type(a) is type(b)
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x, y, rtol=1e-5, atol=2e-6)


def test_heterogeneous_batch(model):
    measured = Signal.now(torch.randn(4, 3), torch.tensor([0, 0, 1, 1], dtype=torch.bool))
    rgb = Signal.now(image(), torch.tensor([1, 1, 0, 0], dtype=torch.bool))
    batch = model.observe({"rgb": rgb, "state": measured})
    assert batch.slots.shape == (4, 5, 48)
    a = model.observe({"rgb": Signal(rgb.values[:2])})
    b = model.observe({"state": Signal(measured.values[2:])})
    torch.testing.assert_close(batch.slots, torch.cat([a.slots, b.slots]), atol=2e-6, rtol=1e-5)
    same(batch, model.observe({"state": measured, "rgb": rgb}))


def test_bad_channels_do_not_leak(model):
    x = torch.randn(4, 3, 6)
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[:, :, 2:] = False
    data = Signal(x.masked_fill(~mask, float("nan")), channels=mask)
    same(model.observe({"state": data}), model.observe({"state": Signal(x[:, :, :2])}))
    mask[:, 1] = False
    a = model.observe({"state": Signal(x, channels=mask)})
    x[:, 1] = torch.inf
    b = model.observe({"state": Signal(x, channels=mask)})
    same(a, b)
    with pytest.raises(ValueError):
        model.observe({"state": Signal(x)})


def test_all_missing_uses_prior(model):
    empty = torch.zeros(4, dtype=torch.bool)
    a = model.observe({"rgb": Signal.now(image(), empty)})
    b = model.observe({"state": Signal.now(torch.full((4, 1), float("nan")), empty)})
    same(a, b)
    assert not b.visible.any() and torch.isfinite(b.slots).all()


@pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 6, 7, 8])
def test_ordered_coordinates_are_complete(length):
    u = torch.randn(4, length, 3)
    modes = fibers(u, [0, length])
    assert not modes[:, 0].any()
    torch.testing.assert_close(modes[:, 1, 0], u.mean(1))
    torch.testing.assert_close(length * basis(length, 7).T @ modes[:, 1], u)
    assert torch.allclose(basis(length, 7)[1:].sum(-1), torch.zeros(7), atol=1e-6)


def test_prefix_causality_even_when_querying_jointly(model):
    history = model.observe({"state": Signal(torch.randn(4, 3, 3))})
    u = torch.randn(4, 8, 2)
    perturbed = u.clone()
    perturbed[:, 4:] += 50
    a = model.predict(history, [("state", 4), ("rgb", 8), ("action", 0)], u)
    b = model.predict(history, [("state", 4), ("rgb", 8), ("action", 0)], perturbed)
    for i in (0, 2):
        torch.testing.assert_close(a.latent[:, i], b.latent[:, i])
        torch.testing.assert_close(a.values[:, i], b.values[:, i])
    assert not torch.allclose(a.latent[:, 1], b.latent[:, 1])
    c = model.predict(history, [("state", 4)], u[:, :4])
    torch.testing.assert_close(c.latent[:, 0], a.latent[:, 0])
    d = model.predict(history, [("action", 0)], cue=torch.randn(4, 24))
    torch.testing.assert_close(d.latent[:, 0], a.latent[:, 2])


def test_inactive_plan_and_padding(model):
    mem = model.observe({"touch": Signal.now(torch.randn(4, 2))})
    u = torch.randn(4, 8, 3)
    mask = torch.zeros(4, dtype=torch.bool)
    req = [("state", 8)]
    omitted = model.predict(mem, req)
    same(omitted, model.predict(mem, req, u * float("nan"), present=mask))
    channels = torch.ones(4, 3, dtype=torch.bool)
    channels[:, -1] = False
    u[:, :, -1] = torch.nan
    same(model.predict(mem, req, u, channels=channels), model.predict(mem, req, u[:, :, :2]))
    with pytest.raises(ValueError):
        model.predict(mem, req, u)


def test_matched_plans_and_memory_reuse(model):
    mem = model.observe({"state": Signal.now(torch.randn(4, 2))})
    u = torch.randint(-4, 5, (4, 8, 2)).float() / 4.0
    choices = torch.stack([u, u.flip(1), -u], 1)
    req = [("touch", 8)]
    net = model.candidates(mem, req, choices, aggregate_only=True)
    torch.testing.assert_close(net.latent[:, 0], net.latent[:, 1])
    full = model.candidates(mem, req, choices, chunk_size=2)
    same(full, model.candidates(mem, req, choices, chunk_size=1))
    assert not torch.allclose(full.latent[:, 0], full.latent[:, 1])
    for i in range(3):
        direct = model.predict(mem, req, choices[:, i])
        torch.testing.assert_close(full.latent[:, i], direct.latent)
        torch.testing.assert_close(full.values[:, i], direct.values)


def test_gradient_never_reaches_late_actions(model):
    u = torch.randn(4, 8, 3, requires_grad=True)
    z = model({"rgb": Signal.now(image())}, [("state", 2)], u)
    z.values.sum().backward()
    assert (u.grad[:, :2] != 0).any() and not (u.grad[:, 2:] != 0).any()


def test_audio_and_text_match_space(model):
    waves = torch.stack([torch.zeros(8000), torch.randn(8000) * 0.05])
    features = SpeechFeatures()
    mel = features(waves)
    assert mel.shape == (2, 64, 64) and mel.dtype == torch.uint8
    assert int(mel[1].max()) > int(mel[1].min())
    torch.testing.assert_close(features(torch.nn.functional.pad(waves, (4000, 4000))), mel)
    text = encode_text(["left", "é"])
    assert text[1, :2].tolist() == [196, 170]
    words = model.target({"text": Signal.now(text)})
    pred = model({"audio": Signal.now(mel)}, [("text", 0)])
    loss, _, _ = objective.match(pred.latent[:, 0], words, torch.tensor([0, 1]))
    loss.backward()
    assert torch.isfinite(loss)
    assert model.encoder.sensors.text.bytes.weight.grad.abs().sum() > 0
    assert model.encoder.sensors.audio.stem[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        features(torch.zeros(4, dtype=torch.long))
    with pytest.raises(ValueError):
        features(torch.tensor([[torch.nan]]))
    for bad in ([""], ["a" * 97], "a"):
        with pytest.raises(ValueError):
            encode_text(bad)


def test_invalid_shapes_and_queries(model):
    with pytest.raises(ValueError):
        Config(width=33, heads=4)
    with pytest.raises(ValueError):
        model.observe({})
    with pytest.raises(ValueError):
        model.observe({"task": Signal.now(torch.randn(1, 2))})
    with pytest.raises(ValueError):
        parse("state", Signal.now(torch.ones(1, CHANNELS + 1)))
    with pytest.raises(ValueError):
        parse("rgb", Signal.now(torch.randn(4, 3, 64, 64)))
    with pytest.raises(ValueError):
        parse("state", Signal(torch.ones(1, 2, 3), times=torch.tensor([0.0, 1.0])))
    mem = model.observe({"state": Signal.now(torch.ones(1, 2))})
    for bad in ([], [("future", -1)], [("state", 65)], [("state", 4.5)]):
        with pytest.raises(ValueError):
            model.predict(mem, bad)
    with pytest.raises(ValueError):
        model.predict(mem, [("state", 4)], torch.randn(1, 2, 3))


def test_boundaries_and_gaps():
    episode = np.repeat(np.arange(3), 11)
    step = np.tile(np.arange(11), 3)
    step[16] = 8
    assert valid_rows(episode, step).tolist() == [2, 24]


def test_paired_physics():
    data = shear.generate(320, 42)
    r = valid_rows(data["episode"], data["step"])
    u = data["action"][r[:, None] + np.arange(8)]
    np.testing.assert_array_equal(u[::2].sum(1), u[1::2].sum(1))
    np.testing.assert_array_equal(u[::2, -1], u[1::2, -1])
    x = data["state"][r + 8]
    np.testing.assert_allclose(x[::2, :2], x[1::2, :2], atol=1e-7)
    assert np.median(np.abs(x[::2, 2] - x[1::2, 2])) > 1e-4
    values = shear.sample(np.random.default_rng(34), 64)
    _, k, pos, depth, moves = values
    state, force = shear.integrate(np.zeros(len(k)), k, pos, depth, moves)
    assert not np.any(state[:, :, 2]) and not np.any(force[:, :, 1])


def mock_dataset(root):
    path = root / "shear"
    path.mkdir()
    files = {}
    for i, split in enumerate(("train", "dev")):
        values = shear.generate(64, 44 + i)
        p = path / (split + ".npz")
        np.savez(p, **values)
        files[split] = dict(windows=128, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    (path / "index.json").write_text(json.dumps(files))


def test_training_resume_and_inference(tmp_path, monkeypatch):
    mock_dataset(tmp_path)
    root = Path.cwd()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "source_hashes", lambda: {"source": "fixture"})
    args = [
        "--root",
        str(tmp_path),
        "--device",
        "cpu",
        "--precision",
        "fp32",
        "--domains",
        "shear",
        "--steps",
        "5",
        "--batch",
        "8",
        "--repacked",
    ]
    train.fit(train.parser().parse_args([*args, "--name", "complete"]))
    train.fit(train.parser().parse_args([*args, "--name", "part", "--stop", "2"]))
    train.fit(train.parser().parse_args([*args, "--name", "part", "--resume"]))
    path = Path("models/multimodal/part.pt")
    with pytest.raises(ValueError):
        load_checkpoint(path, sha256="0" * 64)
    complete = load_checkpoint("models/multimodal/complete.pt")
    resumed = load_checkpoint(path)
    for k, v in resumed.model.state_dict().items():
        torch.testing.assert_close(complete.model.state_dict()[k], v, rtol=0, atol=0)
    norm = resumed.calibration["shear"]
    x = torch.randn(4, 2)
    torch.testing.assert_close(norm.native("touch", norm.normalize("touch", x)), x)
    ds = streams.load("shear", "dev", root=tmp_path, stats=norm.stats, verify=False)
    rows, diag = evaluate.evaluate(resumed.model, ds, 64)
    assert np.isfinite(list(diag.values())).all()
    assert len(rows["net_cart"]) == 128
    for tag in ("persist", "net", "passive"):
        assert evaluate.public_metrics(rows)[tag + "_cart_order"] == 0.5
    assert set(evaluate.public_metrics(rows)) >= {"all_cart", "persist_state", "get_all_state"}
    monkeypatch.chdir(root)


def test_exact_streamed_attention(model):
    value = torch.randn(4, 9, 5)
    pics = image(4 * 3).reshape(4, 3, 64, 64, 3)
    stamps = torch.arange(-8, 1)
    keep = torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    dense = model.observe(
        {"state": Signal(value, times=stamps), "rgb": Signal(pics, keep, stamps[::4])}
    )

    def chunks():
        for i in range(0, 9, 2):
            item = {"state": Signal(value[:, i : i + 2], times=stamps[i : i + 2])}
            if i % 4 == 0:
                item["rgb"] = Signal(
                    pics[:, i // 4 : i // 4 + 1], keep[:, i // 4 : i // 4 + 1], stamps[i : i + 1]
                )
            yield item

    merged = model.observe_stream(chunks())
    same(dense, merged)
    with pytest.raises(ValueError):
        model.observe_stream([])
    with pytest.raises(ValueError):
        model.observe_stream([{"state": Signal(value)}])


def test_signed_area_is_an_ordered_pair_feature():
    from fiber.multimodal import signed_area

    plan = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]])
    assert signed_area(plan)[0, -1, 0, 1].item() == 1.0
    torch.testing.assert_close(signed_area(plan)[:, -1], -signed_area(plan.flip(1))[:, -1])
    assert not signed_area(torch.ones(3, 12, 5)).any()
    torch.testing.assert_close(signed_area(plan[:, :2]), signed_area(plan)[:, :3])


def test_rate_augmented_path():
    model = FiberJEPA(Config(motion=True, width=48, heads=2, depth=1, slots=5, latent=24)).eval()
    test_exact_streamed_attention(model)
    test_gradient_never_reaches_late_actions(model)
    test_matched_plans_and_memory_reuse(model)
    test_bad_channels_do_not_leak(model)
    test_prefix_causality_even_when_querying_jointly(model)


def test_weak_intent_is_separate_from_audio():
    from experiments.multimodal.intent import WORDS, direction

    text = [
        WORDS[i]
        for i in direction(torch.tensor([[2.0, 1.0], [-5.0, 2.0], [-1.0, -7.0], [1.0, 3.0]]))
    ]
    assert text == ["right", "left", "up", "down"]


def test_intervention_update(tmp_path):
    mock_dataset(tmp_path)
    training = streams.load("shear", "train", root=tmp_path, verify=False)
    model = FiberJEPA(Config(motion=True, width=48, heads=2, depth=1, slots=5, latent=24))
    g = torch.Generator().manual_seed(72)
    loss, metrics = objective.batch_loss(model, training, 8, g)
    loss.backward()
    assert metrics["contrast_state"] > 0 and torch.isfinite(loss)
    assert model.encoder.sensors.rates[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        objective.batch_loss(model, training, 7, g)


def test_response_attention_masks_and_prefixes():
    model = FiberJEPA(
        Config(
            motion=True, response=True, stereo=True, width=48, heads=2, depth=1, slots=5, latent=24
        )
    ).eval()
    test_exact_streamed_attention(model)
    test_gradient_never_reaches_late_actions(model)
    test_matched_plans_and_memory_reuse(model)
    test_bad_channels_do_not_leak(model)
    test_all_missing_uses_prior(model)
    test_prefix_causality_even_when_querying_jointly(model)
    test_inactive_plan_and_padding(model)
    assert model.response.kernel.weight.grad.abs().sum() > 0
    assert model.response.gate.weight.grad.abs().sum() > 0
    sequence = {
        name: torch.randn(5, 7, c) for name, c in (("state", 2), ("touch", 6), ("action", 5))
    }
    times = torch.arange(-6, 1)
    valid = torch.rand(5, 7) >= 0.25

    def chunk(a, b):
        return {k: Signal(x[:, a:b], valid[:, a:b], times[a:b]) for k, x in sequence.items()}

    dense = model.observe(chunk(0, 7))
    stream = model.observe_stream([chunk(0, 1), chunk(1, 5), chunk(5, 6), chunk(6, 7)])
    same(dense, stream)
    assert stream.trace.shape == (5, 3, 3, 33)
    with torch.inference_mode():
        cmd = torch.randn(5, 8, 5)
        req = [("touch", 4), ("state", 8)]
        same(model.predict(dense, req, cmd), model.predict(stream, req, cmd))


def test_response_rates_do_not_cross_missing_intervals():
    from fiber.multimodal.response import features

    model = FiberJEPA(Config(motion=True, response=True))
    x = torch.arange(12).float().reshape(1, 3, 4)
    valid = torch.tensor([[True, False, True]])
    m = model.observe({"state": Signal(x, valid)})
    y = features(m.trace)
    torch.testing.assert_close(y[:, :4], x[:, -1])
    assert not y[:, 4:].any()
    mask = torch.tensor([[True, True, True]])
    moved = model.observe({"state": Signal(x, mask, torch.tensor([-6, -2, 0]))})
    z = features(moved.trace).view(1, 8, 16)
    torch.testing.assert_close(z[0, 1, :4], torch.full((4,), 2.0))
    torch.testing.assert_close(z[0, 2, :4], torch.full((4,), 4.0))


def test_trained_aggregate_cannot_recover_order():
    model = FiberJEPA(Config(motion=True, response=True, aggregate=True)).eval()
    m = model.observe({"touch": Signal(torch.randn(4, 3, 5))})
    cmd = torch.randint(-8, 9, (4, 8, 7)).float() / 8
    req = [("state", 8), ("rgb", 8), ("touch", 8)]
    same(model.predict(m, req, cmd), model.predict(m, req, cmd.flip(1)))


def test_generated_exploration_groups(tmp_path):
    from experiments.multimodal import explore
    from experiments.multimodal.download import digest

    r = np.random.default_rng(43)
    n = 8
    trials = [explore.sample(i) for i in range(n)]
    x = np.stack([o[1] for o in trials])
    assert np.all(x != np.floor(x))
    u = np.stack([o[3] for o in trials])
    np.testing.assert_array_equal(u[:, 0], u[:, 1, ::-1])
    np.testing.assert_array_equal(u[:, 0].sum(1), u[:, 1].sum(1))
    assert (u != np.round(u)).any((2, 3)).all()
    path = tmp_path / "explore" / "train.npz"
    path.parent.mkdir()
    trajectory = (
        x[:, None, None, None, :] + u[:, None].cumsum(3) * 5 + r.normal(0, 2, (n, 2, 2, 8, 2))
    )
    np.savez(
        path,
        state=x,
        action=u,
        trajectory=trajectory.astype(np.float32),
        rgb=r.integers(0, 256, (n, 2, 64, 64, 3), dtype=np.uint8),
        target=r.integers(0, 256, (n, 2, 2, 64, 64, 3), dtype=np.uint8),
    )
    (path.parent / "index.json").write_text(
        json.dumps({"train": {"sha256": digest(path), "groups": n}})
    )
    ds = streams.exploration(tmp_path, "cpu", {"state": [[112, 112], [42, 42]]}, verify=False)
    g = torch.Generator().manual_seed(63)
    w = ds.draw(8, g)
    assert torch.equal(w.plan[::4], w.plan[2::4])
    assert torch.equal(w.plan[::2], w.plan[1::2].flip(1))
    rgb = w.history["rgb"].values
    torch.testing.assert_close(rgb[::2], rgb[1::2])
    assert torch.any(rgb[::4] != rgb[2::4])
    model = FiberJEPA(
        Config(motion=True, response=True, width=48, heads=2, depth=1, slots=5, latent=24)
    )
    loss, metrics = objective.batch_loss(model, ds, 16, g)
    loss.backward()
    assert torch.isfinite(loss)
    assert metrics["camera_effect"] > 0 and metrics["command_effect"] > 0
    assert model.encoder.sensors.rgb.stem[0].weight.grad.abs().sum() > 0
    assert model.response.kernel.weight.grad.abs().sum() > 0
