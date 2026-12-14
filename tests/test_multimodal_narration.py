"""Retrieval in both directions, duplicate speech and paired goal interventions."""

import io
import wave

import numpy as np
import pytest
import torch
from test_multimodal_bridge import corpus, small

from experiments.multimodal import bridge_eval, narration_data, spoken_eval
from experiments.multimodal import narration_eval as task


def test_no_cross_talk_or_frames_after_origin():
    torch.manual_seed(9)
    m = small().eval()
    ds = corpus()
    q = np.arange(len(ds.clips["episode"]))
    d = ds.clips
    x = ds.observe(q, "cpu")
    n = len(d["text"])
    link = d["label"][:, None] == np.arange(n)[None]
    alt = bridge_eval.indices(d["session"], d["label"])[0]
    meta = dict(links=link, alternative=alt)
    torch.manual_seed(14)
    z = np.random.default_rng(5).integers(0, 256, (2, n, 4, 64, 64), dtype=np.uint8)
    z[0, 5] = z[0, 1]
    with torch.inference_mode():
        words, audio = task.sentence_bank(m, d["text"], z, "cpu")
        for a in audio[0]:
            assert torch.equal(a[1], a[5])
        ref = task.predict_end(m, x, q, meta, words, audio)
        for key in ("rgb", "wrist"):
            x[key].values[:, -1].zero_()
        x["state"].values[:, -8:-1].add_(20)
        same = task.predict_end(m, x, q, meta, words, audio)
        assert torch.equal(ref, same)
        assert torch.equal(ref[:, 0, :3], ref[:, 1, :3])
        assert not torch.equal(ref[:, 0, 3:], ref[:, 1, 3:])
        with pytest.raises(ValueError, match="foil"):
            task.predict_end(m, x, q, dict(meta, alternative=q), words, audio)


def test_rank_multiple_labels_and_unlabeled_competitor():
    # The third recording is an unannotated distractor for sound-to-scene.
    keys = torch.eye(2)
    speech = (keys, keys, keys)
    x = torch.cat([keys, keys[:1]])
    labels = torch.tensor([[True, True], [False, True], [False, False]])
    out = task.ranks((x, x, x), (keys, keys), [speech, speech], labels)
    assert out["rank_spoken"].shape == (2, 2, 3)
    np.testing.assert_equal(spoken_eval.hits(out["rank_spoken"][:, 0])[:, 0], [1.0, 1.0])
    np.testing.assert_equal(spoken_eval.hits(out["rank_spoken_scene"][:, 0])[:, 0], [0.5, 1.0])
    with pytest.raises(ValueError, match="Missing"):
        task.ranks((x, x, x), (keys, keys), [speech, speech], labels & torch.tensor([True, False]))


def test_pcm_only_and_invalid_voice():
    path = io.BytesIO()
    with wave.open(path, "wb") as f:
        f.setparams((1, 2, 22050, 0, "NONE", ""))
        f.writeframes(np.arange(22050, dtype="<i2").tobytes())
    assert narration_data.signal(path.getvalue()).shape == (16000,)
    with pytest.raises(ValueError, match="Invalid cue"):
        narration_data.render("example", "unsupported")
