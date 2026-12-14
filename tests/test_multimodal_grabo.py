"""Label schema, separation by speaker, and the held-out attribute combinations."""

import numpy as np
import pytest
import torch

from experiments.multimodal import grabo, grabo_data


def test_provenance_and_navigation_only():
    assert len(set(grabo_data.ORDER)) == len(grabo_data.ORDER) == 11
    assert sorted(grabo_data.ORDER) == list(range(2, 13))
    assert grabo_data.semantics(18) == ("turn_rel", "slow", "south")
    assert grabo_data.semantics(23) == ("turn_rel", "fast", "west")
    assert grabo_data.semantics(8) == ("move_rel", "fast", "alot", "backward")
    with pytest.raises(ValueError):
        grabo_data.semantics(24)
    for language in ("english", "dutch"):
        assert len({grabo.prompt(i, language) for i in range(24)}) == 24


@pytest.mark.parametrize("split", grabo.SPLITS)
def test_held_out_commands(split):
    who, y, _ = torch.from_numpy(grabo_data.rows()).T
    attrs = grabo.vocabulary()
    assert len(attrs.unique(dim=0)) == grabo_data.LABELS
    n = len(grabo_data.PEOPLE[split])
    for mode, s, q in grabo.batches(split):
        if mode == "direct":
            assert s is None
            assert q.sum() == n * 288
            continue
        assert not (q & s).any()
        if mode in ("compose", "across"):
            assert not set(who[s].tolist()) & set(who[q].tolist())
            assert s.sum() == (960 if mode == "compose" else 1440)
            assert q.sum() == n * (96 if mode == "compose" else 288)
        if mode == "compose":
            assert not set(y[s].tolist()) & set(y[q].tolist())
            assert set(y[q].tolist()) == {i - 1 for i in grabo.OMIT}
            assert attrs[y[s].long()].any(0).all()


def test_uniform_ties_and_calibration():
    y = torch.from_numpy(grabo_data.rows()[:, 1]).long()
    key = torch.eye(24)
    x = key[y]
    vals = dict(english=key, dutch=torch.zeros_like(key), mel=x, audio=x, predict=x)
    out = grabo.scores(vals, "dev")
    assert len(out) == 36
    np.testing.assert_allclose(out["direct_audio_dutch"], 0.5)
    for k in (
        "direct_predict_english",
        "across_predict_closed",
        "across_acoustic_closed",
        "same1_both_closed",
    ):
        r = out[k].sum(0)
        assert np.trace(r) == r.sum()
    with pytest.raises(ValueError, match="among queries"):
        grabo.fit([x], x, y >= 0, y > 0)
