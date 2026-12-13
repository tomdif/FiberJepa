import numpy as np
import pytest
import torch

from experiments.branch.fit import objective
from experiments.branch.opportunity import fingerprint, gap
from experiments.branch.panel import batches
from experiments.branch.results import compare, hit
from experiments.branch.study import ARMS, check, schedule
from experiments.branch.targets import CONTROL, ROWS, set_targets
from fiber.branch.bank import shortlist
from fiber.branch.features import unique


def test_paired_sources_and_runs():
    check()
    for name, n, total in (("fresh", 1750, 54250), ("public", 1050, 13650), ("pilot", 300, 3300)):
        src = [(shape, r["episode"]) for shape, _, ids in batches(name) for r in ids]
        assert len(src) == n and len(schedule(name)) * n == total
        if name == "fresh":
            assert len(set(src)) == n
            new = set(src)
        else:
            assert not new.intersection(src)


def test_shortlist_preserves_best_and_deduplicates_prefixes_only():
    s = torch.arange(53).float()[None, :].flip(1)
    y = torch.zeros(1, 53, 10, 8)
    result = shortlist(s, y)
    assert result[0, 0].item() == 52 and result.unique().numel() == 8
    u = torch.zeros(1, 3, 10, 2)
    u[0, 1, 5] = 1
    u[0, 2, 4] = 1
    assert unique(u).tolist() == [[True, False, True]]


def test_field_excludes_second_copy_and_wraps_rotations():
    m = torch.zeros(1, 1, 5)
    m[..., 4] = 360.0
    assert gap(m).item() == 0.0
    e = torch.zeros(1, 1, 3, 5)
    e[0, 0, 0, 0] = 20.0
    e[0, 0, 1, 4] = 40.0
    out = fingerprint(m, e, torch.tensor([[[True, True, False]]]))
    assert out.shape == (1, 1, 315)
    torch.testing.assert_close(out[0, 0, list(ROWS)], torch.tensor([1.0, 0.35, 0.50]))


@pytest.mark.parametrize("tag", CONTROL)
def test_nominal_controls_do_not_depend_on_other_goals(tag):
    v = torch.rand(4, 8, 315)
    valid = torch.ones(4, 8, dtype=torch.bool)
    p = set_targets({"field": v, "valid": valid}, tag)
    keep = list(ROWS) if tag == "point" else [ROWS[0]]
    q = torch.zeros_like(v)
    q[..., keep] = v[..., keep]
    torch.testing.assert_close(p(q), p(v))
    torch.testing.assert_close(p.reconstruct(p(v)), q, atol=5e-6, rtol=0)


def test_zero_weight_really_detaches_an_unused_loss():
    n = 3
    batch = {"valid": torch.ones(n, 8, dtype=torch.bool)}
    out = []
    for k, dim in [("latent", 40), ("grade", 4), ("soft", 4), ("motion", 5)]:
        batch[k] = torch.rand(n, 8, dim)
        out.append(torch.zeros(n, 8, dim, requires_grad=True))
    obj, _ = objective(out, batch, "embed")
    grad = torch.autograd.grad(obj, out)
    assert [bool(g.abs().sum()) for g in grad] == [True, False, False, True]


def test_hits_and_clustered_decision(monkeypatch):
    import experiments.branch.results as mod

    monkeypatch.setattr(mod, "DRAWS", 1000)
    assert hit(np.array([0, 5, 10, 15]), 10).tolist() == [0, 1, 1, 0]
    rng = np.random.default_rng(209)
    episodes = np.repeat(np.arange(6), 2)
    shape = np.repeat(["a", "b"], 6)
    table = {k: np.zeros((12, 3), int) for k in ARMS["fresh"]}
    table["bank"] = np.zeros((12, 1), int)
    table["open_embed"][:] = rng.integers(1, 3, (12, 3)) * 5
    r = compare(table, episodes, shape, True)
    assert r["passes_all"] and r["pairs"]["open_embed__bank__10"]["wins"] == 36
    table["open_point"][:] = 5
    assert not compare(table, episodes, shape, True)["passes_all"]
