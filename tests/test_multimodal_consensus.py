"""Tests for multiple descriptions, scope of training supervision and exact restart."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from experiments.multimodal import (
    consensus,
    consolidate,
    spoken,
    spoken_data,
    spoken_objective,
    streams,
)
from fiber.multimodal import Config, FiberJEPA, load_checkpoint


def corpus():
    rng = np.random.default_rng(560)
    owner = np.repeat(np.arange(8), 3)
    text = spoken_data.encode(
        [
            s
            for i in range(8)
            for s in (f"the bird bird {i}", f"the bird bird {i}", f"the plane {i}")
        ]
    )
    return spoken.Corpus(
        "train",
        owner,
        spoken.labels(text),
        np.zeros(len(owner), bool),
        rng.integers(256, size=(8, 80, 80, 3), dtype=np.uint8),
        text,
        rng.integers(256, size=(len(owner), 4, 64, 64), dtype=np.uint8),
    )


def targets(ds, mode):
    return consensus.build(ds, mode, "cpu", limit=256, minimum=1, maximum=1)


def network():
    return FiberJEPA(
        Config(
            width=48, heads=3, depth=1, slots=4, latent=24, motion=True, stereo=True, response=True
        )
    )


def test_repeated_recording_and_word_only_vote_once():
    ds = corpus()
    first = next(consensus.groups(ds))
    assert first == {b"the": 2, b"bird": 1, b"plane": 1, b"0": 2}
    group = targets(ds, "group")
    one = targets(ds, "one")
    assert group.words == one.words == 11
    a, b = (v.rows(ds, np.arange(6)) for v in (group, one))
    assert torch.equal(a[0], a[1]) and torch.equal(a[1], a[2]) and not torch.equal(a[0], a[3])
    assert torch.equal(b[0], b[1]) and not torch.equal(b[1], b[2])
    torch.testing.assert_close(a.sum(-1), torch.ones(6))
    assert targets(ds, "group").info == group.info
    for split in ("dev", "val"):
        other = replace(ds, split=split)
        with pytest.raises(ValueError):
            targets(other, "group")
        with pytest.raises(ValueError):
            group.rows(other, np.arange(6))
        with pytest.raises(ValueError):
            consensus.draw(other, 4, 71, "cpu")


@pytest.mark.parametrize("mode", ["one", "group"])
def test_training_control_reproduces_inputs_and_retrieval_objective(mode):
    ds = corpus()
    words = targets(ds, mode)
    signals, y = consensus.draw(ds, 8, 51, "cpu", words)
    for k, v in ds.sample(8, 51, "cpu").items():
        torch.testing.assert_close(asdict(signals[k]), asdict(v), rtol=0, atol=0)
    m = network()
    head = consensus.Readout(m.config.latent, words.words)
    expected, details = spoken_objective.batch(m, signals, omit="rgb")
    cost, info = consensus.loss(m, signals, "rgb", head, y)
    torch.testing.assert_close(expected, info["base_loss"], rtol=0, atol=0)
    torch.testing.assert_close(cost, expected + consensus.WEIGHT * info["word_loss"])
    for k in details:
        if k != "loss":
            torch.testing.assert_close(details[k], info[k], rtol=0, atol=0)
    cost.backward()
    assert torch.isfinite(head.prototypes.grad).all()
    assert head.prototypes.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        consensus.loss(m, signals, "rgb", None, y)


def test_projection_absent_in_export_and_exact_resume(tmp_path, monkeypatch):
    ds = corpus()
    m = network()
    parent = tmp_path / "parent.pt"
    torch.save(
        dict(
            format="fiber-multimodal-v1",
            model=m.state_dict(),
            config=asdict(m.config),
            count=sum(p.numel() for p in m.parameters()),
            step=0,
            steps=1,
            normalization={},
        ),
        parent,
    )
    d = streams.Dataset(
        "reacher",
        dict(
            episode=torch.zeros(64),
            step=torch.arange(64),
            rgb=torch.randint(256, (64, 64, 64, 3), dtype=torch.uint8),
            state=torch.randn(64, 5),
            action=torch.rand(64, 2) * 2 - 1,
        ),
        torch.arange(2, 56),
        {},
        "",
        [],
        None,
        None,
        torch.arange(-2, 1),
        torch.arange(-2, 0),
        torch.tensor([1, 4, 8]),
        torch.arange(8),
    )
    table = targets(ds, "group")
    monkeypatch.setattr(consensus, "build", lambda *args: table)
    monkeypatch.setattr(spoken, "load", lambda *args: ds)
    monkeypatch.setattr(
        consolidate.continual,
        "replay",
        lambda *args: {k: d for k in consolidate.goal_learning.SOURCES},
    )

    def fit(name, *flags):
        consolidate.fit(
            consolidate.parser().parse_args(
                [
                    str(parent),
                    "--name",
                    name,
                    "--mode",
                    "group",
                    "--goals",
                    "slots",
                    "--steps",
                    "4",
                    "--batch",
                    "8",
                    "--captions",
                    "8",
                    "--probe",
                    "2",
                    "--report",
                    "2",
                    "--save",
                    "2",
                    "--output",
                    str(tmp_path),
                    "--work",
                    str(tmp_path / "work"),
                    "--logs",
                    str(tmp_path),
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                    *flags,
                ]
            )
        )

    fit("whole")
    fit("resume", "--stop", "2")
    with pytest.raises(ValueError):
        fit("resume", "--resume", "--goals", "short")
    fit("resume", "--resume")
    whole, part = (load_checkpoint(tmp_path / (name + ".pt")) for name in ("whole", "resume"))
    torch.testing.assert_close(whole.model.state_dict(), part.model.state_dict(), rtol=0, atol=0)
    assert whole.model.state_dict().keys() == m.state_dict().keys()
    assert whole.info["consolidation"]["auxiliary"] == table.words * m.config.latent
    rows = [
        json.loads((tmp_path / (n + ".json")).read_text())["trace"] for n in ("whole", "resume")
    ]
    assert rows[0] == rows[1]
    assert [r["practice"] is not None for r in rows[0]] == [False, True, False, True]
