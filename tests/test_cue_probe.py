import numpy as np
import pytest
import torch

from experiments.multimodal import bridge
from experiments.multimodal import cue_probe as probe
from fiber.multimodal import FiberJEPA, Signal


def sample(n=6):
    rng = np.random.default_rng(2)

    def x(*shape):
        return rng.normal(size=(n, *shape)).astype("f")

    return {
        "target": x(7),
        "hist": x(8, 8),
        "pooled": x(192),
        "latent": x(2, 128),
        "passive": x(7),
        "cues": x(5, 128),
        "label": np.arange(n),
        "session": np.arange(n) // 2,
    }


def test_no_information_from_target_or_omitted_features():
    d = sample()
    for arm in probe.ARMS:
        x, base = probe.features(d, arm)
        assert x.shape == (len(base), 519)
        changed = dict(d, target=d["target"] * 9, cues=-d["cues"])
        if arm != "full":
            changed.update(latent=-d["latent"], pooled=-d["pooled"])
        if arm == "history":
            changed["passive"] = d["passive"] * 5
        for original, control in zip((x, base), probe.features(changed, arm), strict=True):
            assert torch.equal(original, control)
    with pytest.raises(ValueError):
        probe.features(d, "other")


def test_goal_is_a_disjoint_residual():
    torch.manual_seed(315)
    model = probe.Readout(11).eval()
    x = torch.randn(8, 11)
    q = torch.randn(8, 128)
    a, b = model(x, q)
    c, zero = model(x, torch.zeros_like(q))
    assert torch.equal(a, c) and torch.equal(zero, torch.zeros_like(zero))
    assert b.abs().max() > 0
    assert torch.equal(model(x, -q)[1], -b)
    y = torch.randn_like(a)
    d = torch.autograd.grad(probe.objective(a, b, y), a)[0]
    assert torch.equal(d, (a - y).sign() / a.numel())


def test_lags_and_latents_cannot_see_hidden_suffix():
    torch.manual_seed(492)
    model = FiberJEPA().eval()
    state = torch.randn(2, 24, 7)
    m = torch.ones(2, 24, dtype=torch.bool)
    m[:, 11] = False
    times = torch.arange(-23, 1).expand(2, -1)
    x = Signal(state, m, times)
    other = state.clone()
    other[:, 16:] = 1e4
    other[:, 11] = -1e4
    y = Signal(other, m, times)
    with torch.no_grad():
        a, b = [probe.read(model, bridge.prefix({"state": s})) for s in (x, y)]
    for k, v in a.items():
        assert torch.equal(v, b[k])
    assert torch.equal(a["hist"][:, 3, :7], state[:, 15])


def test_null_forecast_identical_for_all_swaps():
    d = sample()
    model = probe.Readout(519).eval()
    e = probe.errors(model, d, "full")
    assert e.shape == (6, 2, 5, 4)
    assert np.all(e[..., 0] == e[:, 0, 0, 0, None, None])
    assert (np.abs(e[:, 0, :, -1] - e[:, 1, :, -1]) > 1e-6).any()
    with pytest.raises(ValueError):
        probe.authorize("blind", "test")


def test_credit_pairs_both_voices_before_grouping():
    from experiments.multimodal import cue_report as report

    n = 12
    rows = {"session": np.arange(n) // 2, "familiar": np.arange(n) < 6, "parent": np.ones(n)}
    e = np.ones([n, 2, 5, 4])
    for j, d in enumerate(probe.STRENGTH):
        e[:, 0, 1, j] -= d
        e[:, 0, 2, j] -= d / 2
    report.validate(e, n)
    tbl, ci = report.summarize(
        rows, {(a, 817): e for a in probe.ARMS}, "dev", probe.PILOT, draws=64
    )
    assert len(tbl) == 3 * 3 * 3 * 3
    for suffix in ("vs_wrong", "vs_none"):
        v = ci["novel"]["full_817_0.25_" + suffix]
        assert v["units"] == 3 and v["n"] == 6
        assert v["difference"] == -0.1875
    e[0, 1, 0, 0] += 0.1
    with pytest.raises(ValueError, match="Null cue"):
        report.validate(e, n)
    e[0, 1, 0, 0] = 1
    e[1, 0, 0, 1] = 1.2
    with pytest.raises(ValueError, match="Nonlinear"):
        report.validate(e, n)
