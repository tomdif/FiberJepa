"""Tests for the motion selector, student replay, and paired CLEAR evaluator."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.multimodal.omni_v11_clear_paired25 import (
    PairedCubeView,
    compare,
    matched_pair,
    schedule,
)
from experiments.multimodal.omni_v11_grid9_controls import sample_train
from experiments.multimodal.omni_v11_grid9_distill_recovery import replay_batch, window_pools
from experiments.multimodal.omni_v11_grid9_recovery import (
    RecoveredPolicy,
    RelationalGrid9Policy,
    base_model,
    fit_gate,
)


def test_split_by_episode_and_no_eval_frames():
    sp = dict(train_eps=[0, 2], ep_off=[0, 12, 24], ep_len=[12] * 3, pixels=np.repeat(np.arange(3), 12))
    events = {"source": {"event_starts": [(2, 3, 4)]}}
    sampled = list(sample_train({"source": sp}, events, 32))
    assert [target for _, target in sampled] == [0, 1]
    assert all((frames == 2 * y).all() for frames, y in sampled)
    y = (torch.arange(120) % 4 == 0).long()
    features = (2 * y - 1).float()[:, None, None].expand(-1, 3, 5)
    beta, bias, stats = fit_gate(features, y, 4)
    assert stats["held_episodes"] == 12 and stats["train_episodes"] == 108
    assert torch.equal((features[:, 0] @ beta + bias >= 0).long(), y)
    with pytest.raises(ValueError):
        fit_gate(features, torch.ones_like(y), 1)


@torch.no_grad()
def test_routing_preserves_both_experts_and_old_state_dict():
    torch.manual_seed(123)
    ordinary = base_model(6)
    policy = RecoveredPolicy(ordinary).eval()
    r = RelationalGrid9Policy(base_model(6)).eval()
    # Distinct action heads on a shared backbone.
    ordinary.load_state_dict(
        {k: v for k, v in r.base.state_dict().items() if not k.startswith("sys1_")}, strict=False
    )
    rgb = torch.randint(0, 255, (4, 72, 72, 3), dtype=torch.uint8)
    cur, goal = ordinary.encoder(rgb).chunk(2)
    hc = ordinary.encode_history(
        cur[:, None].repeat(1, ordinary.hist_len, 1, 1), torch.zeros(2, ordinary.hist_len - 1, 2)
    )
    _, ref = ordinary.sys1_modes_and_cat(cur, goal, hc)
    _, push = r.forward_logits(cur, goal, hc)
    assert not torch.equal(ref, push)
    assert not any("role_flags" in key for key in r.state_dict())
    policy.load_state_dict(policy.state_dict() | r.state_dict())
    policy.beta.zero_()
    for sign, expected in [(-1, ref), (1, push)]:
        policy.intercept.fill_(sign)
        _, got = policy.forward_logits(cur, goal, hc)
        torch.testing.assert_close(got, expected, atol=0, rtol=0)


def test_distillation_batch_respects_event_and_episode_bounds():
    sp = dict(
        ep_off=[0, 12],
        ep_len=[12, 12],
        pixels=np.broadcast_to(np.arange(24, dtype=np.uint8)[:, None, None, None], (24, 72, 72, 3)),
        action=np.zeros((24, 2)),
    )
    index = {"x": {"event_starts": [(1, 3, 5)], "all_starts": [(0, 3), (1, 3)]}}
    pools = window_pools(index)
    assert pools == ([("x", 0, 3, 1)], [("x", 1, 3, 5)])
    x, _ = replay_batch({"x": sp}, pools, np.random.default_rng(2), 4, 12)
    assert (x[:6, -1, 0, 0, 0] < 12).all() and (x[6:, -1, 0, 0, 0] >= 20).all()
    sp["ep_len"] = [4, 4]
    with pytest.raises(ValueError, match="boundary"):
        replay_batch({"x": sp}, pools, np.random.default_rng(2), 4, 12)


def test_balanced_order_and_clustered_results():
    order = schedule(100)
    assert len(set(order)) == len(order) == 300
    for s in [0, 1, 42]:
        assert sum(k == s and idx % 2 == 0 for idx, (k, _) in enumerate(order)) == 50
    rows = [
        dict(episode_id=e, v10={"solved": a}, v11={"solved": b})
        for e, a, b in [(1, 0, 1), (1, 1, 0), (2, 0, 1), (3, 1, 1)]
    ]
    stats = compare(rows, reps=1000)
    assert stats["n"] == 4 and stats["distinct_episodes"] == 3
    assert (stats["gain_pp"], stats["gained"], stats["lost"]) == (25, 2, 1)
    assert stats["ci95_episode_pp"][0] >= 0


def test_cube_initial_view_switches_to_live():
    env = SimpleNamespace(render=lambda: np.array([7]), step=lambda u: u)
    proxy = PairedCubeView(env, np.array([4]))
    proxy.render()[0] = 42
    assert proxy.render()[0] == 4
    assert proxy.step(1) == 1
    assert proxy.render()[0] == 7


def test_reset_guard_and_budget_guard():
    db = SimpleNamespace(task="pusht", act=np.zeros((2, 2)))
    env = SimpleNamespace(render=lambda: np.array([0]), _get_obs=lambda: np.ones(3))
    planners = {
        "v10": SimpleNamespace(run_episode=lambda *a, **kw: (False, 0, [0] * kw["budget"])),
        "v11": SimpleNamespace(
            run_episode_v11=lambda *a, **kw: dict(solved=True, first_hit=1, steps_executed=1)
        ),
    }

    def run(reset):
        return matched_pair(db, env, dict(start_row=2, goal_row=3), 5, reset, planners, False)

    assert run(lambda *a: np.array([0]))["v10"]["steps"] == 25
    idx = iter([0, 1])
    with pytest.raises(RuntimeError, match="Reset mismatch"):
        run(lambda *a: np.array([next(idx)]))
    planners["v10"].run_episode = lambda *a, **kw: (False, 0, [0] * 26)
    with pytest.raises(RuntimeError, match="Inconsistent"):
        run(lambda *a: np.array([0]))
