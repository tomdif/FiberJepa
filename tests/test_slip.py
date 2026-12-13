"""Causal and matched-budget checks independent of Warp and control weights."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.slip.collect import BATCH, FRICTION, NORMAL, STEPS, verify
from experiments.slip.controller import Effects, Remember
from experiments.slip.data import pack, sequence
from experiments.slip.fit import objective, predict
from experiments.slip.meter import instrument
from experiments.slip.model import MEMORY, MODES, Adaptation, innovation, normalize, prior
from fiber.contour.model import FrameJEPA
from fiber.pro.model import initial, next_state


def setup():
    torch.manual_seed(6382)
    base = FrameJEPA().requires_grad_(False).eval()
    base.initialize_kernel(torch.eye(2)[None] * torch.tensor([12.0, 4.0, 0.6])[:, None, None])
    pose = torch.tensor([111.0, 85.0, 111.0, 110.0, 1.0, 0.0]).repeat(3, 1)
    boxes = torch.tensor([0.0, -10.0, 30.0, 6.0, 0.0, 9.0, 8.0, 15.0]).repeat(3, 1)
    act = torch.rand(3, 7, 2) * 0.16
    act[:, :, 1] += 0.8
    states = [initial(pose)]
    for u in act.unbind(1):
        nxt = states[-1][:, :6].clone()
        nxt[:, 0:4] += u.repeat(1, 2) * 4
        states.append(next_state(states[-1], nxt, u))
    x = torch.cat([torch.stack(states, 1), boxes[:, None].expand(-1, 8, -1)], -1)
    data = pack(base, x, act, torch.rand(3, 7, 4), torch.ones(3))
    return base, x, act, data


def test_exclusive_prefix_and_no_row_leakage():
    delta = torch.randn(3, 7, 17)
    delta[..., -1].abs_()
    memories = prior(delta)
    assert torch.equal(memories[:, 0], torch.zeros_like(memories[:, 0]))
    for j in range(delta.shape[1]):
        torch.testing.assert_close(memories[:, j], normalize(delta[:, :j].sum(1)))
    delta[1, 3:, :-1] += 100
    other = prior(delta)
    assert torch.equal(other[[0, 2]], memories[[0, 2]])
    assert torch.equal(other[1, :4], memories[1, :4])
    assert not torch.equal(other[1, 4:], memories[1, 4:])


def test_targets_and_future_measurements_cannot_change_the_current_command_forecast():
    base, x, a, d = setup()
    net = Adaptation()
    with torch.no_grad():
        net.pose[-1].weight.normal_(std=0.1)
    out = predict(net, d)
    x[:, 4:, 2:4] += 4
    changed = pack(base, x, a, torch.randn(3, 7, 4), torch.zeros(3))
    changed["future"].add_(100)
    newer = predict(net, changed)
    for i in (0, 1, 2, 4):
        assert torch.equal(out[i][:, :4], newer[i][:, :4])
    assert not torch.equal(out[4][:, 4:], newer[4][:, 4:])
    assert not predict(net, changed, False)[-1].any()


def test_online_memory_equals_training_prefix_and_resets_per_batch():
    base, x, a, d = setup()
    net = Adaptation()
    policy = SimpleNamespace(n=3, geometry=torch.cat([torch.zeros(3, 2), x[:, 0, 15:]], 1), tick=0)
    effects = Effects(base, net, 3, 11)
    solver = Remember(policy, effects, SimpleNamespace(solve=lambda x: x), True)
    history = predict(net, d)[-1]
    for j in [*range(7), 0]:
        policy.tick = j
        solver.solve(x[:, j, :15])
        expect = history[:, j, None].expand(-1, 11, -1)
        torch.testing.assert_close(
            effects.context.view(3, 11, MEMORY), expect, atol=2e-6, rtol=1e-5
        )
    assert not solver.total.any()


def test_force_branch_is_only_supervised_in_the_declared_conditions():
    _, _, _, d = setup()
    net = Adaptation()
    for mode, (_, _, forces, coefficient) in MODES.items():
        net.zero_grad(set_to_none=True)
        value, stats = objective(net, d, mode)
        assert torch.isfinite(stats).all()
        value.backward()
        assert (net.memory.past.weight.grad is not None) == forces
        assert (net.memory.material.weight.grad is not None) == coefficient


def test_zero_adjustment_preserves_forecast_and_stationary_evidence_is_zero():
    base, x, a, _ = setup()
    net = Adaptation()
    with torch.no_grad():
        net.pose[-1].bias.fill_(2)
    model = Effects(base, net, 3, 1, strength=0.0)
    assert torch.equal(base.rollout(x[:, 0], a), model.rollout(x[:, 0], a))
    y, _ = base.step(x[:, 0], a[:, 0])
    _, w = innovation(x[:, 0], y, x[:, 0], x[:, 0, 4:6])
    assert not w.any()


def test_malformed_instrumentation_and_impulses_are_rejected(tmp_path):
    source = tmp_path / "sample.py"
    source.write_text("bad file")
    with pytest.raises(ValueError, match="Unexpected upstream"):
        instrument(source)
    dims = (len(FRICTION), BATCH, STEPS)
    inputs = dict(code=np.zeros((BATCH, STEPS + 1, 6)))
    trace = dict(after=np.zeros((*dims, 6)), impulse=np.zeros((*dims, 4)), drift=np.zeros(3))
    verify(trace, inputs)
    trace["impulse"][0, 1, 1] = [10.0, -1.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="Friction cone"):
        verify(trace, inputs)
    trace["after"][NORMAL, 0, 0, 0] = 1.0
    with pytest.raises(ValueError, match="Reference RGB mismatch"):
        verify(trace, inputs)


def test_sequences_pair_same_actions_and_retain_material_order():
    dims = (2, len(FRICTION), BATCH, STEPS)
    rng = np.random.default_rng(627)
    acts = rng.normal(size=(2, BATCH, STEPS, 2)).astype("f")
    first = np.zeros((2, BATCH, 6))
    first[:, :, 4] = 1
    inputs = (np.zeros((*dims, 6)), np.zeros((*dims, 4)), first, acts, np.zeros((2, BATCH, 8)))
    state, a, _, label = sequence(*inputs, "cpu")
    assert torch.equal(state[:, 1:, 6:8], a)
    assert torch.equal(state[:, 2:, 8:10], a[:, :-1])
    for j, mu in enumerate(FRICTION):
        assert torch.all(label.view(*dims[:-1])[:, j] == mu)
        torch.testing.assert_close(a.view(*dims, 2)[:, j], torch.tensor(acts))


def test_pressure_loss_ignores_tangential_labels():
    _, _, _, d = setup()
    net = Adaptation()
    pressure = objective(net, d, "pressure")[0]
    shear = objective(net, d, "shear")[0]
    d["impulse"][..., 1:] += 12.0
    assert torch.equal(pressure, objective(net, d, "pressure")[0])
    assert objective(net, d, "shear")[0] > shear


def test_forecasts_keep_history_fixed_and_constant_probe_has_no_information():
    from experiments.slip.probe import fit_probe, forecasts, memories

    base, x, a, _ = setup()
    x = x.repeat(1, 3, 1)[:, :22]
    a = a.repeat(1, 3, 1)
    features = pack(base, x, a, torch.zeros(3, 21, 4), torch.ones(3))
    net = Adaptation()
    h = memories(net, features)
    actual = forecasts(base, net, x, a, h)
    assert actual.shape == (3, 3, 4, 3)
    torch.testing.assert_close(actual, forecasts(base, None, x, a, None))
    blank = np.zeros((len(FRICTION) * BATCH, 5, 16))
    assert abs(fit_probe(blank, blank)["21"]["r2"]) < 1e-9


def test_grip_summary_is_paired_and_excludes_reference_from_shift():
    from experiments.slip.pilot_report import COLS, COUNT, analyze

    fits, tags, levels = (0, 42), ("tempo", "shear"), (0.08, 0.3, 0.7)
    rows = [",".join(COLS)]
    for j in range(3):
        for seed in fits:
            for policy in tags:
                for grip in levels:
                    for i in range(COUNT):
                        success = (grip == 0.3) == (policy == "tempo")
                        times = "16,25" if success else "17,-1"
                        rows.append(f"{j},{i},{seed},{policy},{grip},{times}")
    text = "\n".join(rows) + "\n"
    args = (3, tags, levels, fits, [("shear", "tempo")])
    r = analyze(text, *args, draws=100)
    score = r["contrasts"]["shear__tempo"]
    assert r["attempts"] == 3 * len(fits) * len(tags) * len(levels) * COUNT
    assert score["shift"]["interval95_pp"] == [100.0, 100.0]
    assert score["shift"]["wins"] == 3 * len(fits) * 2 * COUNT
    assert score["0.3"]["losses"] == 3 * len(fits) * COUNT
    with pytest.raises(ValueError, match="Hold"):
        analyze(text.replace("16,25", "17,25"), *args, draws=100)
    with pytest.raises(ValueError, match="Order"):
        analyze(text.replace("0.08", "0.30"), *args, draws=100)
