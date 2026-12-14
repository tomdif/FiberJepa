"""Recording membership, causal cutoff, sensor loss and exact continuation."""

import hashlib
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from test_multimodal_continual import dataset, environment

from experiments.multimodal import (
    audit,
    bridge,
    bridge_data,
    bridge_eval,
    bridge_mix,
    bridge_objective,
    bridge_overlap,
    bridge_report,
    continual,
    integrate,
    narration_train,
    spoken,
    spoken_data,
)
from fiber.multimodal import Calibration, Config, FiberJEPA, Signal, load_checkpoint


def corpus():
    rng = np.random.default_rng(8)
    durations = np.array([11, 12, 20, 24, 28, 37, 48, 51, 55, 62, 70, 100])
    n = len(durations)
    clips = dict(
        text=spoken_data.encode(["place a cup " + str(k) for k in range(10)]),
        session=np.repeat(np.arange(3), 4),
        label=np.arange(n) % 10,
        episode=np.arange(n),
        state=rng.normal(size=(n, 48, 7)).astype(np.float32),
        measured=np.arange(-48, 0)[None] >= -durations[:, None],
        times=np.stack([bridge_data.select(v) - v + 1 for v in durations]),
        rgb_valid=np.ones((n, 8), bool),
        wrist_valid=rng.random((n, 8)) > 0.5,
    )
    for k in bridge.CAMERAS:
        clips[k] = rng.integers(256, size=(n, 8, 64, 64, 3), dtype=np.uint8)
    clips["wrist_valid"][::2] = False
    return bridge.Recordings("train", clips, Calibration({"state": [[0.0] * 7, [1.0] * 7]}))


def small():
    return FiberJEPA(
        Config(
            width=48, heads=3, depth=1, latent=24, slots=4, motion=True, stereo=True, response=True
        )
    )


def test_frame_grid_and_language_overlap():
    for n in (11, 12, 44, 150):
        x = bridge_data.select(n)
        assert len(x) == 8 and x[0] == 0 and x[-1] == n - 1 and np.all(np.diff(x) > 0)
    with pytest.raises(ValueError):
        bridge_data.select(10)
    sentences = bridge_overlap.strings(spoken_data.encode(["Pick up blue.", "put down green"]))
    assert sentences == ["pick up blue", "put down green"]
    x = bridge_overlap.describe(
        sentences, np.array([0, 0, 1]), {"pick up blue"}, {"put down", "green"}
    )
    assert x["novel"] == x["novel_familiar_words"] == x["linked_novel"] == 1
    with pytest.raises(ValueError):
        bridge_overlap.strings(spoken_data.encode(["Hi", "hi!"]))


def test_sampler_keeps_together_and_avoids_duplicate_targets():
    ds = corpus()
    d = ds.clips
    for seed in range(20):
        rows = bridge.related(d["session"], d["label"], 8, np.random.default_rng(seed), ds.groups)
        assert len(set(d["label"][rows])) == len(set(rows)) == 8
        assert np.unique(d["session"][rows[:4]]).size == 1
        a, _, _ = ds.sample(8, seed, "cpu", grouped=True)
        assert torch.stack([s.present.any(1) for s in a.values()]).any(0).all()
    with pytest.raises(ValueError):
        replace(ds, split="test").sample(4, 83, "cpu")
    with pytest.raises(ValueError):
        bridge.related(d["session"], d["label"], 11, np.random.default_rng(2), ds.groups)


def test_future_payload_erased_at_origin_and_language_isolation():
    ds = corpus()
    full = ds.observe(np.arange(12), "cpu")
    alternate = {}
    for k, s in full.items():
        y = s.values.clone()
        future = s.times > -bridge.HORIZON
        y[future] = ~y[future] if y.dtype == torch.uint8 else torch.nan
        alternate[k] = replace(s, values=y)
    a, b = bridge.prefix(full), bridge.prefix(alternate)
    assert a["state"].present[:, -1].all()
    assert not a["state"].times[:, -1].any()
    for k, s in a.items():
        assert (s.times <= 0).all() and torch.isfinite(s.values).all()
        assert torch.equal(s.values, b[k].values)
        assert not s.values[~s.present].any()
    assert torch.equal(a["state"].values[:, -1], full["state"].values[:, -9])
    m = small().eval()
    u = m.observe(a)
    v = m.observe(b)
    for p, q in zip(u, v, strict=True):
        assert torch.equal(p, q)
    with pytest.raises(ValueError):
        bridge.prefix(dict(full, text=Signal.now(torch.ones(12, 2, dtype=torch.long))))


def test_reverse_and_repeat_keep_visual_gaps_and_clock():
    ds = corpus()
    x = ds.observe(np.arange(12), "cpu")
    for k, v in x.items():
        a = bridge.reverse(v)
        r = bridge.repeat(v)
        assert torch.equal(bridge.reverse(a).values, v.values)
        for s in (a, r):
            assert torch.equal(s.times, v.times) and torch.equal(s.present, v.present)
        for i, mask in enumerate(v.present):
            if mask.any():
                assert torch.equal(a.values[i, mask], v.values[i, mask].flip(0))
                assert torch.equal(
                    r.values[i, mask], v.values[i, mask][-1:].expand_as(r.values[i, mask])
                )
    assert set(bridge.transform(x, "pose")) == {"state"}
    assert set(bridge.transform(x, "still")) == {"rgb"}


@pytest.mark.parametrize("mode", bridge_objective.MODES[1:])
def test_insertion_and_shared_gradients(mode, monkeypatch):
    base = small().eval()
    m = integrate.extend(base, "area", True).eval()
    ds = corpus()
    audio = None
    if mode in bridge_mix.FOLLOWUP:
        bank = np.random.default_rng(50).integers(256, size=(10, 2, 4, 64, 64), dtype=np.uint8)
        monkeypatch.setattr(narration_train, "load", lambda: bank)
        sampler = bridge_mix.Sampler(ds, mode)
        x, y, t, audio = sampler.sample(8, 30, "cpu")
        if mode in ("spoken_future", "random_future"):
            p, q, s = ds.sample(8, 30, "cpu")
            assert torch.equal(s.values, t.values)
            for target, reference in ((x, p), (y, q)):
                for key in reference:
                    assert torch.equal(target[key].values, reference[key].values)
        assert len(np.unique(ds.clips["label"][sampler.select(8, 30)])) == 8
    else:
        x, y, t = ds.sample(8, 30, "cpu", grouped=mode != "plain")
    for a, b in zip(m.observe(x), base.observe(x), strict=True):
        assert torch.equal(a, b)
    with pytest.raises(ValueError):
        bridge_objective.loss(m, dict(x, text=t), y, t, mode)
    loss, stats = bridge_objective.loss(m, x, y, t, mode, audio=audio)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert ("guided_error" in stats) == (mode == "future" or mode in bridge_mix.FOLLOWUP)
    assert ("heard" in stats) == (mode in bridge_mix.NARRATED)
    if audio is not None:
        assert stats["voiced"] == 0.5
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in m.encoder.sensors.audio.parameters()
        )
    for module in (m.encoder.sensors.rgb, m.encoder.sensors.text, m.encoder.paths, m.decode):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_recovery(tmp_path, monkeypatch):
    old = environment(tmp_path)
    photos, clips = dataset(), corpus()
    monkeypatch.setattr(continual, "replay", lambda *a: dict(shear=old))
    monkeypatch.setattr(spoken, "load", lambda *a: photos)
    monkeypatch.setattr(bridge, "load", lambda *a: clips)
    model = small()
    first = tmp_path / "initial.pt"
    torch.save(
        {
            "format": "fiber-multimodal-v1",
            "config": asdict(model.config),
            "step": 10,
            "steps": 11,
            "model": model.state_dict(),
            "count": sum(p.numel() for p in model.parameters()),
            "normalization": {},
        },
        first,
    )
    common = [
        str(first),
        "--device",
        "cpu",
        "--precision",
        "fp32",
        "--batch",
        "8",
        "--clips",
        "4",
        "--captions",
        "4",
        "--steps",
        "4",
        "--paths",
        "area",
        "--output",
        str(tmp_path),
        "--work",
        str(tmp_path / "resume"),
        "--logs",
        str(tmp_path),
    ]
    for extra in [
        ["--name", "all"],
        ["--name", "parts", "--stop", "2"],
        ["--name", "parts", "--resume"],
    ]:
        integrate.fit(integrate.parser().parse_args(common + extra))
    assert (
        audit.record(tmp_path / "parts.json")["trace"]
        == audit.record(tmp_path / "all.json")["trace"]
    )
    a, b = [load_checkpoint(tmp_path / (k + ".pt")) for k in ("all", "parts")]
    assert a.calibration == b.calibration and "bridge" in b.calibration
    assert all(
        torch.equal(p, q) for p, q in zip(a.model.parameters(), b.model.parameters(), strict=True)
    )


def test_joint_assignment_cue_swap_and_forecast_ledger():
    ds = corpus()
    ds.clips["familiar"] = ds.clips["label"] < 4
    x = bridge_eval.evaluate(small().eval(), ds, torch.device("cpu"))
    spec = dict(
        videos=12,
        sentences=10,
        keys=hashlib.sha256(b"".join(ds.clips[k].tobytes() for k in bridge_eval.META)).hexdigest(),
    )
    bridge_report.validate(x, spec)
    assert not (x["label"][x["left"]] == x["label"][x["right"]]).any()
    assert np.array_equal(x["session"][x["alternative"]], x["session"])
    assert np.all(x["label"][x["alternative"]] != x["label"])
    assert x["error_guided"].shape == (12, 7)
    rows, metrics = bridge_report.measure("mini", x)
    assert len(rows) > 35
    assert bridge_report.compare(x, metrics, metrics, draws=25)["all"]["full"]["difference"] == 0
    assert "error_guided_vs_error_passive" in bridge_report.compare(x, metrics, draws=25)["all"]
    x["rank_full"][0, 0] = 100
    with pytest.raises(ValueError):
        bridge_report.validate(x, spec)
    a, b, c = bridge_eval.indices(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 1]))
    assert a.tolist() == [1, 0, 0, 0] and b.tolist() == [0] and c.tolist() == [1]
