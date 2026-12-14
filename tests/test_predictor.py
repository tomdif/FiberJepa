"""Unified inference through the installable package. No release files required."""

import hashlib

import pytest
import torch
import torch.nn.functional as F

from fiber.multimodal import Bundle, Config, FiberJEPA, SpeechFeatures
from fiberjepa import Predictor, Query, Signal, nearest
from fiberjepa.agreement import AgreementHead


@pytest.fixture()
def agent():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = FiberJEPA(
            Config(width=48, heads=2, slots=4, depth=1, latent=24, stereo=True, motion=True)
        ).eval()
        yield Predictor(Bundle(model, {}, {}))


@pytest.mark.parametrize("block", [1, 7, 128])
def test_stream_exact_across_axes_and_blocks(block):
    g = torch.Generator().manual_seed(19)
    x = torch.randn(2, 5, 13, generator=g)
    keys = torch.randn(89, 13, generator=g)
    scores = F.normalize(x, dim=-1) @ F.normalize(keys, dim=-1).T
    expected, idx = scores.topk(5)
    result = nearest(x, iter(keys.split(17)), k=5, block_size=block, query_block_size=3)
    assert result.count == 89
    torch.testing.assert_close(result.indices, idx)
    torch.testing.assert_close(result.scores, expected)


def test_partial_selection_ties_inside_and_across_cutoff():
    x = torch.eye(4)
    keys = torch.eye(4).repeat_interleave(torch.tensor([1, 2, 4, 51]), 0)
    order = (x @ keys.T).argsort(dim=1, descending=True, stable=True)
    for k in (1, 3, 4):
        for size in (20, 64):
            got = nearest(x, keys, block_size=size, k=k)
            torch.testing.assert_close(got.indices, order[:, :k])


def test_stable_ties_and_scale():
    keys = torch.tensor([[0.0, 1], [1, 0], [2, 0], [0, 1], [1e30, 0], [1e-33, 0]])
    q = torch.tensor([1e30, 0.0])
    for size in (1, 3, 6):
        found = nearest(q, keys, k=5, block_size=size)
        assert found.indices.tolist() == [1, 2, 4, 5, 0]
        assert found.scores.tolist() == [1, 1, 1, 1, 0]


@pytest.mark.parametrize(
    "bad",
    [
        torch.tensor([[float("nan"), 0]]),
        torch.tensor([[float("inf"), 0]]),
        torch.zeros(1, 2),
        torch.ones(2, 1),
        torch.empty(0, 2),
        torch.ones(2),
        torch.ones(2, 2).long(),
    ],
)
def test_reject_invalid_candidate_even_in_last_block(bad):
    with pytest.raises(ValueError):
        nearest(torch.ones(2, 2), iter([torch.ones(10, 2), bad]))


def test_reject_ambiguous_searches():
    with pytest.raises(ValueError):
        nearest(torch.ones(2), [])
    with pytest.raises(ValueError):
        nearest(torch.ones(2), torch.ones(1, 2), k=2)
    with pytest.raises(ValueError):
        nearest(torch.zeros(2), torch.ones(3, 2))
    for invalid in ({"k": True}, {"query_block_size": -1}, {"block_size": 0}):
        with pytest.raises(ValueError):
            nearest(torch.ones(2), torch.ones(2, 2), **invalid)
    with pytest.raises(ValueError, match="SHA"):
        Predictor.from_checkpoint("missing.pt", sha256=None)


@pytest.mark.parametrize("relation", [False, True])
def test_optional_agreement_is_pinned_and_passive(agent, tmp_path, relation):
    from fiberjepa.relations import RelationHead

    agent.info["sha256"] = "a" * 64
    file = tmp_path / "probe.pt"
    example = {
        "state": Signal(torch.randn(1, 3, 2)),
        "action": Signal(torch.randn(1, 2, 1)),
        "touch": Signal.now(torch.randn(1, 2)),
    }
    before = agent.predict(example, [("state", 4)])
    width = agent.model.config.latent
    head = RelationHead(width, "history") if relation else AgreementHead()
    packet = dict(
        format="fiber-agreement-v1",
        config=dict(variant="predictive", weight=agent.info["sha256"]),
        count=sum(v.numel() for v in head.parameters()),
        model=head.state_dict(),
    )
    if relation:
        packet.pop("config")
        packet.update(
            format="fiber-relations-v1",
            spec=dict(mode="history", latent=width, weight=agent.info["sha256"]),
        )
    torch.save(packet, file)
    sha = hashlib.sha256(file.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="load_agreement"):
        agent.agreement(example)
    with pytest.raises(ValueError, match="digest"):
        agent.load_agreement(file, sha256="b" * 64)
    state = torch.get_rng_state()
    agent.load_agreement(file, sha256=sha)
    assert torch.equal(state, torch.get_rng_state())
    torch.testing.assert_close(
        agent.agreement(example).probabilities, head.assess(agent.model, example).probabilities
    )
    torch.testing.assert_close(agent.predict(example, [("state", 4)]), before, atol=0, rtol=0)
    agent.info["sha256"] = "c" * 64
    with pytest.raises(ValueError, match="different predictor"):
        agent.load_agreement(file, sha256=sha)


def test_speech_and_text_paths(agent):
    pcm = torch.randn(2, 8000)
    audio = agent.word(pcm)
    torch.testing.assert_close(audio.values[:, 0], SpeechFeatures()(pcm))
    with pytest.raises(ValueError, match="speech"):
        agent.word(torch.randn(1, 16001))
    pcm[1, 7000:] = torch.nan
    audio = agent.speech(pcm, torch.tensor([8000, 7000]))
    assert audio.values.shape == (2, 4, 64, 64)
    keys = agent.embed({"text": agent.text(["left", "right", "walk " * 30])})
    with torch.no_grad():
        latent = agent.model({"audio": audio}, [("text", 0)]).latent[:, 0]
    result = agent.retrieve({"audio": audio}, ("text", 0), keys, k=2)
    assert result.indices.tolist() == (latent @ keys.T).topk(2).indices.tolist()
    assert not result.scores.requires_grad


def test_joint_queries_and_masked_sensors(agent):
    image = agent.image(torch.randint(256, (1, 64, 64, 3), dtype=torch.uint8))
    with pytest.raises(ValueError, match="uint8"):
        agent.image(image.values[:, 0].float())
    cue = agent.embed({"text": agent.text(["walk away"])})
    stereo = agent.stereo(torch.randn(1, 2, 19200))
    first = Query({"wrist": image, "audio": stereo}, [("state", 4), ("touch", 1)], cue=cue)
    second = Query({"state": Signal(torch.randn(1, 8, 6))}, [("text", 0)], torch.randn(1, 4, 3))
    rows = [first, second]
    for row, out in zip(rows, agent.batch(rows), strict=True):
        reference = agent.predict(row.history, row.requests, plan=row.plan, cue=row.cue)
        torch.testing.assert_close(out, reference, atol=3e-6, rtol=2e-5)
        assert not out.latent.requires_grad


@pytest.mark.parametrize("use_slots", [True, False])
def test_direct_action_query_matches_benchmark(agent, use_slots):
    from experiments.multimodal import goal_plans, practice_run

    raw = torch.randint(256, (2, 112, 112, 3), dtype=torch.uint8)
    rgb = torch.from_numpy(goal_plans.frame(raw.numpy()))
    goal = rgb.flip(0)
    plan = agent.propose(
        {"rgb": agent.image(rgb)}, {"rgb": agent.image(goal)}, axes=5, slot_differences=use_slots
    )
    base = practice_run.PairedGoal if use_slots else goal_plans.ImageGoal
    expected = base(agent.model, "inverse").plan(raw.numpy(), raw.flip(0).numpy(), 5)
    assert plan.shape == (2, 8, 5)
    torch.testing.assert_close(plan, torch.from_numpy(expected), rtol=1e-5, atol=1e-6)


def test_compare_streamed_plans_to_dense_forecasts(agent):
    history = {"state": Signal(torch.randn(2, 7, 3))}
    target = {"state": Signal.now(torch.randn(2, 3))}
    plans = torch.randn(2, 41, 4, 2)
    with torch.no_grad():
        f = agent.model.candidates(agent.model.observe(history), [("state", 4)], plans)
        score = (f.latent[:, :, 0] * agent.embed(target)[:, None]).sum(-1)
    result = agent.rank_plans(
        history, ("state", 4), iter(plans.split(12, dim=1)), target, k=4, block_size=7
    )
    assert result.count == 41
    torch.testing.assert_close(result.scores, score.topk(4).values)
    torch.testing.assert_close(result.indices, score.topk(4).indices)
    with pytest.raises(ValueError):
        agent.rank_plans(history, ("audio", 4), plans, target)
    with pytest.raises(ValueError):
        agent.rank_plans(history, ("state", 0), plans, target)
    with pytest.raises(ValueError):
        agent.rank_plans(history, ("state", 4), [], target)
    with pytest.raises(ValueError):
        agent.rank_plans(history, ("state", 4), [plans, plans[..., :1]], target)
