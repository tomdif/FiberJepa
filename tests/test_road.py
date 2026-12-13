"""Synthetic checks for the offline driving comparison. No external assets needed."""


import numpy as np
import pytest
import torch

from experiments.road import cache, fitting, model, paths, report, study


def sample(n=5):
    rng = np.random.default_rng(17)
    return dict(
        native_score=rng.uniform(0.15, 0.98, (n, 32)).astype("f"),
        trajectory=rng.normal(size=(n, 32, 8, 3)).astype("f"),
        query_feature=rng.normal(size=(n, 32, 256)).astype("f"),
        predicted_factors=rng.uniform(size=(n, 32, 6)).astype("f"),
        candidate_id=np.tile(np.arange(32), (n, 1)),
    )


def test_features_are_label_free_and_leave_the_focal_choice_out():
    raw = sample()
    a, n, w, center = paths.signals(raw)
    sub = {k: raw[k] for k in ("trajectory", "native_score")}
    b, score, base = paths.local(sub)
    assert torch.equal(n, score) and torch.equal(center, base)
    assert torch.equal(a["path"], b) and b.shape == (5, 32, 58)
    raw["query_feature"] *= 0
    raw["predicted_factors"] += 1
    assert torch.equal(paths.signals(raw)[0]["path"], b)
    with pytest.raises(ValueError, match="Only trajectory"):
        paths.local({**sub, "score": np.zeros(5)})
    assert not w.diagonal(dim1=1, dim2=3).any()
    torch.testing.assert_close(w.sum(-1), torch.ones(5, 32, 9))
    y = torch.rand(5, 32)
    data = model.encode(y, w, "field")
    y[:, 4] = 2
    assert torch.equal(model.encode(y, w, "field")[:, 4], data[:, 4])
    assert data.shape == (5, 32, 108)


def test_direction_grouping_and_permutation():
    raw = sample()
    x, n, w, c = paths.signals(raw)
    rng = np.random.default_rng(16)
    perm = rng.permutation(32)
    for k in raw:
        raw[k] = raw[k][:, perm]
    a, b, s, d = paths.signals(raw)
    for name, arr in x.items():
        torch.testing.assert_close(arr[:, perm], a[name], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w[:, perm][:, :, :, perm], s)
    fit, teacher = model.train(x["path"], n, torch.rand_like(n), w, "field", 18, epochs=(1,))
    for v in teacher.values():
        assert not v.requires_grad
    u = fitting.score(n, c, model.predict(fit[1], x["path"], n))
    v = fitting.score(b, d, model.predict(fit[1], a["path"], b))
    assert np.array_equal(u.numpy(), perm[v.numpy()])
    assert torch.equal(model.choose(n, torch.randn_like(n), 0.0, 0.0), n.argmax(-1))


def test_isolation_and_tamper_detection():
    x = sample()
    row = {k: v[0] for k, v in x.items()}
    cache.validate(row)
    row["candidate_id"] = np.roll(row["candidate_id"], 3)
    with pytest.raises(ValueError, match="Candidate order"):
        cache.validate(row)
    rows = [
        dict(token="0" * 16, log_name="one_00000_00150", role="fit"),
        dict(token="a" * 16, log_name="one_00150_00230", role="test"),
    ]
    with pytest.raises(ValueError, match="Cross-split"):
        cache.split(rows)
    with pytest.raises(ValueError, match="Outcome role"):
        cache.labels(None, cache.Bank("test", (), (), {}, ()))
    h = study.fingerprint
    assert h({"b": 2, "a": torch.ones(1)}) == h({"a": torch.ones(1), "b": 2})
    assert h(torch.ones(2)) != h(torch.ones(1, 2))
    assert h(torch.ones(2)) != h(torch.ones(2).long())


def test_cluster_weights_and_pairing():
    d = report.paired([1.0, 0.0, 0.0, 0.0, 0.0], [1, 4, 3, 1, 1])
    assert d["sequences"] == 3125 and d["balanced"] == 20 and d["change"] == 10
    assert d["leave_one_out"][0] == 0.0
    rng = np.random.default_rng(2026)
    all_rows = []
    for size in (8, 12, 35, 61, 84):
        target = rng.uniform(size=(size, 32, len(cache.OBSERVED)))
        choices = rng.integers(0, 32, size=(size, len(study.KEYS)))
        all_rows.append(report.totals(target, choices))
    s = report.summarize(all_rows)
    comp = s["comparisons"]["field__native"]
    assert (
        abs(comp["change"] - s["scores"]["field"]["score"] + s["scores"]["native"]["score"]) < 1e-7
    )
    assert comp["wins"] + comp["losses"] + comp["tied"] == 200
    all_rows[0]["paired"]["field__native"]["wins"] += 1
    with pytest.raises(ValueError, match="Paired counts"):
        report.summarize(all_rows)
