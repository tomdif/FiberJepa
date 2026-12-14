"""Same-scene inverse conditioning, trajectory boundaries and recovery tests."""

import json
from dataclasses import asdict

import pytest
import torch

from experiments.multimodal import goal_learning as goals
from experiments.multimodal import practice, practice_lock, practice_report, practice_run, streams
from fiber.multimodal import Config, FiberJEPA, Signal, load_checkpoint


def network():
    torch.manual_seed(174)
    return FiberJEPA(
        Config(
            width=48, heads=3, depth=1, slots=4, latent=24, motion=True, response=True, stereo=True
        )
    )


def data():
    g = torch.Generator().manual_seed(58)
    return streams.Dataset(
        "pusht",
        {
            "step": torch.arange(48).repeat(2),
            "episode": torch.arange(2).repeat_interleave(48),
            "rgb": torch.randint(256, (96, 64, 64, 3), generator=g, dtype=torch.uint8),
            "state": torch.randn(96, 4, generator=g),
            "action": torch.rand(96, 2, generator=g) * 2 - 1,
        },
        torch.cat([torch.arange(2, 40), torch.arange(50, 88)]),
        {"state": [[0.0] * 4, [1.0] * 4]},
        "",
        [],
        None,
        None,
        torch.arange(-2, 1),
        torch.arange(-2, 0),
        torch.tensor([1, 4, 8]),
        torch.arange(8),
    )


def test_inverse_uses_only_current_anchors_and_goal_slots():
    net = network()
    current = net.observe({"state": Signal.now(torch.randn(3, 5))})
    desired = net.observe({"touch": Signal.now(torch.randn(3, 2))})
    query = [("action", 4), ("state", 8)]
    baseline = net.predict(current, query, cue=net.encoder.embed(desired))
    original = net.inverse(current, desired, query, slot_differences=False)
    torch.testing.assert_close(original, baseline, rtol=0, atol=0)
    rich = net.inverse(current, desired, query)
    edited = desired._replace(
        anchors=desired.anchors + 200, visible=~desired.visible, trace=desired.trace + 10
    )
    torch.testing.assert_close(net.inverse(current, edited, query), rich, rtol=0, atol=0)
    assert not torch.allclose(rich.values, original.values)
    assert not torch.allclose(rich.latent, net.inverse(current, current, query).latent)
    for bad in ([], [("action", 0)], [("action", 4), ("state", 0)]):
        with pytest.raises(ValueError):
            net.inverse(current, desired, bad)
    with pytest.raises(ValueError):
        net.inverse(current, desired._replace(slots=desired.slots[:2]), query)


def test_every_goal_has_a_contiguous_recording():
    ds = data()
    expected = list(range(2, 16)) + list(range(50, 64))
    assert goals.eligible(ds).tolist() == expected
    ds.data["step"][9] += 5
    assert goals.eligible(ds).tolist() == list(range(10, 16)) + list(range(50, 64))
    ds.data["episode"][70] += 10
    assert goals.eligible(ds).tolist() == list(range(10, 16))
    ds.data["step"][18] += 1
    with pytest.raises(ValueError):
        goals.eligible(ds)


def test_pair_controls_match_sampling():
    ds = data()
    rows = goals.eligible(ds)
    long = goals.schedule(5, 60, "slots")
    assert long == goals.schedule(5, 60, "cue")
    assert set(long[:30]) == {(k, d) for k in goals.SOURCES for d in goals.DISTANCES}
    assert [(k, 8) for k, d in long] == goals.schedule(5, 60, "short")
    assert goals.schedule(5, 60, "replay") == [(None, None)] * 60
    g, h = (torch.Generator().manual_seed(31) for _ in range(2))
    a, b, c, p = goals.examples(ds, rows, 24, 16, g)
    x, y, z, q = goals.examples(ds, rows, 8, 16, h)
    assert torch.equal(a, x) and torch.equal(p, q) and torch.equal(b, y)
    assert y is z and not torch.equal(b, c)
    assert torch.equal(goals.choices(p, g), goals.choices(q, h))


def test_duplicate_programs_and_ties():
    paths = goals.choices(torch.arange(8).view(8, 1, 1), torch.Generator())
    assert torch.equal(paths[:, 0, 0, 0], torch.arange(8))
    assert all(len(torch.unique(r)) == 8 for r in paths)
    scores = torch.zeros(8, 8, requires_grad=True)
    nll, hit = goals.contrast(scores, paths)
    assert hit == 0.125
    nll.backward()
    assert torch.isfinite(scores.grad).all() and (scores.grad[:, 0] < 0).all()
    loss, hit = goals.contrast(scores, torch.zeros_like(paths))
    assert hit == 1 and loss == 0
    paths[:, 3] = paths[:, 0]
    assert goals.contrast(scores, paths)[1] == 0.25


@pytest.mark.parametrize("mode", goals.MODES)
def test_all_modes_resume_exactly(tmp_path, monkeypatch, mode):
    n = network()
    file = tmp_path / "parent.pt"
    torch.save(
        dict(
            format="fiber-multimodal-v1",
            model=n.state_dict(),
            config=asdict(n.config),
            count=sum(p.numel() for p in n.parameters()),
            steps=1,
            step=0,
            normalization={},
        ),
        file,
    )
    ds = data()
    monkeypatch.setattr(practice.continual, "replay", lambda *args: {k: ds for k in goals.SOURCES})

    def fit(name, *flags):
        practice.fit(
            practice.parser().parse_args(
                [
                    str(file),
                    "--mode",
                    mode,
                    "--name",
                    name,
                    "--steps",
                    "4",
                    "--report",
                    "2",
                    "--save",
                    "2",
                    "--probe",
                    "2",
                    "--batch",
                    "8",
                    "--output",
                    str(tmp_path),
                    "--work",
                    str(tmp_path / "resume"),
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

    fit("unbroken")
    fit("split", "--stop", "2")
    assert not (tmp_path / "split.pt").exists()
    fit("split", "--resume")
    a, b = [load_checkpoint(tmp_path / (k + ".pt")).model for k in ("unbroken", "split")]
    torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
    assert not torch.equal(n.cue.weight, b.cue.weight) or mode == "replay"
    s, t = [
        json.loads((tmp_path / (k + ".json")).read_text())["trace"] for k in ("split", "unbroken")
    ]
    assert s == t and len(t) == 4
    spec = json.loads((tmp_path / "split.json").read_text())["practice"]
    assert practice_lock.schedule(spec, s, goals.SOURCES)["steps"] == 4
    with pytest.raises(ValueError):
        practice_lock.schedule(spec, [dict(s[0], distance=90), *s[1:]], goals.SOURCES)
    assert all(("goal_norm" in row) == (mode != "replay") for row in s)


def test_practice_policy_all_actuators_and_controls():
    from experiments.multimodal import goal_plans

    ds = data()
    model = network().eval()
    for k in ("cue", "replay", "short", "slots"):
        assert practice_run.extra("practice_" + k)["slot_differences"] == (k in ("short", "slots"))
    with pytest.raises(ValueError):
        practice_run.extra("unknown")
    current, goal = ds.data["rgb"][:6].numpy().reshape(2, 3, 64, 64, 3)
    for rule in goal_plans.METHODS:
        y = practice_run.PairedGoal(model, rule).plan(current, goal, 5)
        assert y.shape == (3, 8, 5) and abs(y).max() <= 1
        if rule == "hold":
            assert not y.any()


def test_goal_summary_does_not_count_failures_as_early_success():
    tasks = practice_report.goal_report.TASKS

    def records(first):
        return {k: dict(images=[[i, i, 0] for i in range(4)], first=first) for k in tasks}

    rows = {
        practice_report.PRIMARY: records([0, 20, 1, 49]),
        practice_report.REFERENCE: records([0, 15, 50, 0]),
        "unified_s0_hold": records([1, 0, 0, 0]),
    }
    info = practice_report.head_to_head(rows, draws=100)
    main = practice_report.PRIMARY
    assert info["totals"]["pooled"][main] == {"n": 16, "8": 4, "15": 4, "25": 8, "50": 12}
    assert info["pooled_diagnostics"][main] == dict(
        beyond_hold=12, lost_hold=4, restricted_mean_commands=30.0
    )
    rows["unified_s0_hold"][tasks[0]]["images"].reverse()
    with pytest.raises(ValueError):
        practice_report.head_to_head(rows, draws=10)
