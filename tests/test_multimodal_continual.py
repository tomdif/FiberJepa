"""Learning on new sound, language and image triples must not change the inference graph."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.multimodal import continual as c
from experiments.multimodal import (
    continual_lock,
    shear,
    spoken,
    spoken_data,
    spoken_objective,
    streams,
    train,
)
from experiments.multimodal.download import digest
from experiments.multimodal.robot_data import store
from fiber.multimodal import Config, FiberJEPA, load_checkpoint


def dataset():
    rng = np.random.default_rng(54)
    owner = np.repeat(np.arange(8), 2)
    texts = [
        ("A complete spoken description of a blue ocean. " * 3) if j == 0 else f"caption {j // 2}"
        for j in range(16)
    ]
    x = spoken_data.encode(texts)
    ids = spoken.labels(x)
    assert ids[0] != ids[1] and ids[2] == ids[3]
    return spoken.Corpus(
        "train",
        owner,
        ids,
        np.zeros(len(owner), bool),
        rng.integers(0, 256, (8, 80, 80, 3), dtype=np.uint8),
        x,
        rng.integers(0, 256, (16, 4, 64, 64), dtype=np.uint8),
    )


def test_sampling_keeps_true_pairs_without_ambiguous_negatives():
    ds = dataset()
    rng = np.random.default_rng(31)
    for _ in range(50):
        rows = spoken.distinct(ds.owner, ds.phrase, 6, rng)
        assert len(set(ds.owner[rows])) == len(set(ds.phrase[rows])) == 6
    with pytest.raises(ValueError):
        spoken.distinct(ds.owner, ds.phrase, 12, rng)
    a, b = (ds.sample(4, 128, "cpu") for _ in range(2))
    for k in a:
        torch.testing.assert_close(a[k].values, b[k].values)
    with pytest.raises(ValueError):
        replace(ds, split="val").sample(4, 128, "cpu")
    q = ds.signal("rgb", np.array([0, 1, 2, 3]), "cpu")
    assert torch.equal(q.values[0], q.values[1])
    assert q.values.shape == (4, 1, 64, 64, 3)


def test_caption_prediction_is_independent_of_missing_sensor():
    signals = dataset().sample(6, 32, "cpu")
    model = FiberJEPA(
        Config(width=48, heads=3, depth=1, slots=4, latent=24, response=True, stereo=True)
    ).eval()
    key, outs = spoken_objective.encode(model, signals)
    assert len(key) == 3 and len(outs) == 6
    assert ("rgb", "audio") not in spoken_objective.encode(model, signals, bridge=True)[1]
    for k in spoken.MODALITIES:
        alt = dict(signals)
        alt[k] = alt[k].__class__(
            alt[k].values.flip(0), alt[k].present.flip(0) if alt[k].present is not None else None
        )
        _, other = spoken_objective.encode(model, alt)
        for (s, t), z in outs.items():
            if t == k:
                assert torch.equal(z, other[s, t])
        with pytest.raises(ValueError):
            spoken_objective.joint(model, signals, k)
    loss, log = spoken_objective.batch(model, signals, omit="text")
    loss.backward()
    assert "joint_to_text" in log
    for enc in ("text", "rgb", "audio"):
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in getattr(model.encoder.sensors, enc).parameters()
        )


def test_first_order_protection_and_unused_parameters():
    old = torch.tensor([1.0, 0.0, 0.0])
    new = torch.tensor([-3.0, 4.0, 0.0])
    projected, stats = c.combine(old, new, True)
    naive, _ = c.combine(old, new, False)
    assert stats["cosine"].item() == pytest.approx(-0.6)
    torch.testing.assert_close(projected, torch.tensor([1.0, 0.8, 0.0]) / np.sqrt(1 + 0.8**2))
    assert projected[0] > naive[0]
    zero = torch.zeros_like(old)
    for a, b in ((zero, old), (old, zero), (zero, zero), (old, old)):
        x, meta = c.combine(a, b, True)
        assert torch.isfinite(x).all() and torch.linalg.vector_norm(x) <= 1.00001
        assert all(torch.isfinite(z) for z in meta.values())
    l, r, h = [torch.nn.Parameter(torch.ones(2)) for _ in range(3)]
    l.grad = torch.ones_like(l)
    save = c.save_gradients([l, r, h])
    r.grad = -torch.ones_like(r)
    c.install([l, r, h], save, True)
    assert l.grad.sum() > 0 and r.grad.sum() < 0 and h.grad is None


def test_install_preserves_convolution_strides():
    w = torch.nn.Parameter(torch.zeros(8, 3, 5, 5).to(memory_format=torch.channels_last))
    g = torch.arange(w.numel(), dtype=torch.float32).view_as(w)
    w.grad = g.clone(memory_format=torch.channels_last)
    c.install([w], [None], True)
    assert w.grad.stride() == w.stride()
    torch.testing.assert_close(w.grad, g / g.norm())


def environment(tmp_path):
    file = tmp_path / "shear" / "train.npz"
    store(file, **shear.generate(32, 17))
    (file.parent / "index.json").write_text(
        json.dumps({"train": {"sha256": digest(file), "windows": 64}})
    )
    return streams.load("shear", root=tmp_path, verify=False)


@pytest.mark.parametrize("mode", c.MODES)
def test_joint_gradients_are_finite(tmp_path, mode):
    model = FiberJEPA(
        Config(
            width=48, heads=3, depth=1, slots=4, latent=24, response=True, stereo=True, motion=True
        )
    )
    before = model.encoder.sensors.audio.stem[0].weight.detach().clone()
    opt = c.optimize(model, torch.device("cpu"))
    spec = dict(
        mode=mode, steps=16, lr=0.001, batch=8, captions=4, probe=16, precision="fp32", seed=1
    )
    prior = None if mode == "captions" else (environment(tmp_path), True)
    log = c.update(model, opt, dataset(), prior, torch.Generator(), 0, spec)
    assert log["caption_norm"] > 0 and (log["rehearsal_norm"] > 0) == (mode != "captions")
    assert log["relative_update"] > 0
    assert not torch.equal(before, model.encoder.sensors.audio.stem[0].weight)


def test_joint_recovery_exact(tmp_path, monkeypatch):
    old = environment(tmp_path)
    train.fit(
        train.parser().parse_args(
            [
                "--name",
                "first",
                "--domains",
                "shear",
                "--repacked",
                "--steps",
                "2",
                "--motion",
                "--response",
                "--reciprocal",
                "--device",
                "cpu",
                "--batch",
                "8",
                "--precision",
                "fp32",
                "--root",
                str(tmp_path),
                "--work",
                str(tmp_path / "initial"),
                "--output",
                str(tmp_path),
                "--logs",
                str(tmp_path / "initial"),
            ]
        )
    )
    ds = dataset()
    monkeypatch.setattr(c, "replay", lambda *args: dict(shear=old))
    monkeypatch.setattr(spoken, "load", lambda *args: ds)
    monkeypatch.setattr(spoken_data, "INDEX", tmp_path / "shear" / "index.json")
    options = [
        str(tmp_path / "first.pt"),
        "--device",
        "cpu",
        "--batch",
        "8",
        "--precision",
        "fp32",
        "--captions",
        "4",
        "--steps",
        "4",
        "--output",
        str(tmp_path),
        "--log",
        str(tmp_path / "reports"),
        "--work",
        str(tmp_path / "stage"),
    ]
    c.run(c.parser().parse_args(options + ["--name", "whole"]))
    c.run(c.parser().parse_args(options + ["--name", "part", "--stop", "2"]))
    with pytest.raises(ValueError, match="Different"):
        c.run(c.parser().parse_args(options + ["--name", "part", "--resume", "--seed", "42"]))
    c.run(c.parser().parse_args(options + ["--name", "part", "--resume"]))
    data = json.loads((tmp_path / "reports" / "part.json").read_text())
    spec, trace = data["continuation"], data["trace"]
    stats = continual_lock.schedule(spec, trace, ["shear"])
    assert 0 <= stats["conflicts"] <= spec["steps"] == stats["steps"]
    with pytest.raises(ValueError, match="order"):
        continual_lock.schedule(spec, trace[::-1], ["shear"])
    trace[1]["loss"] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        continual_lock.schedule(spec, trace, ["shear"])
    a, b = [load_checkpoint(tmp_path / (k + ".pt")) for k in ("whole", "part")]
    assert a.calibration == b.calibration and a.info["continuation"] == b.info["continuation"]
    assert all(torch.equal(t, b.model.state_dict()[k]) for k, t in a.model.state_dict().items())


def test_rehearsal_matches_original_bitwise(tmp_path):
    from copy import deepcopy

    from experiments.multimodal import withhold

    old = environment(tmp_path)
    ds = dataset()
    x = FiberJEPA(
        Config(
            width=48, heads=3, depth=1, slots=4, latent=24, response=True, stereo=True, motion=True
        )
    )
    y = deepcopy(x)
    opts = [c.optimize(m, torch.device("cpu")) for m in (x, y)]
    spec = dict(
        mode="projected",
        steps=16,
        lr=0.00025,
        batch=8,
        captions=4,
        probe=2,
        precision="fp32",
        seed=42,
    )
    for i in range(3):
        args = (ds, (old, bool(i % 2)), torch.Generator(), i)
        a = c.update(x, opts[0], *args, spec)
        b = withhold.step(y, opts[1], *args, dict(spec, withheld="all"))
        assert a == b
        for k, t in x.state_dict().items():
            assert torch.equal(t, y.state_dict()[k])


@pytest.mark.parametrize("missing", spoken.MODALITIES)
def test_caption_withholding_blocks_the_gradient(missing):
    from experiments.multimodal import withhold

    x = FiberJEPA(
        Config(
            width=48, heads=3, depth=1, slots=4, latent=24, response=True, stereo=True, motion=True
        )
    )
    data = dataset().sample(6, 42, torch.device("cpu"))
    with pytest.raises(ValueError):
        withhold.pair(x, data)
    del data[missing]
    loss, stats = withhold.pair(x, data)
    assert set(stats) == {"loss"} | {a + "_to_" + b for a in data for b in data if a != b}
    loss.backward()
    for sensor in spoken.MODALITIES:
        grads = [p.grad for p in getattr(x.encoder.sensors, sensor).parameters()]
        if sensor == missing:
            assert all(t is None for t in grads)
        else:
            assert any(t is not None and t.abs().sum() > 0 for t in grads)
