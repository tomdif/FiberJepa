"""A mixed caption request should agree with independent calls on each subset."""

import wave

import numpy as np
import pytest
import torch

from experiments.multimodal.spoken_data import decode_image
from fiber.multimodal import Bundle, Config, FiberJEPA
from fiberjepa import Predictor, describe


def test_rank_mixed_and_individual():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(458)
        predictor = Predictor(
            Bundle(
                FiberJEPA(
                    Config(width=48, heads=2, slots=4, depth=1, latent=24, stereo=True, motion=True)
                ).eval(),
                {},
                {},
            )
        )
        img = torch.randint(0, 256, (1, 64, 64, 3), dtype=torch.uint8)
        pcm = torch.randn(1, 38617)
        sentences = ["Two dogs.   ", "A bird.", "A picture of the sea. " * 6]
        scores = describe.rank(predictor, sentences, pixels=img, waveform=pcm, top=5, block=2)
        assert set(scores) == {"audio", "rgb", "rgb+audio"}
        context = {"audio": predictor.speech(pcm), "rgb": predictor.image(img)}
        gallery = predictor.embed({"text": predictor.text([s.strip().lower() for s in sentences])})
        for key, answers in scores.items():
            expected = predictor.retrieve(
                {k: context[k] for k in key.split("+")}, ("text", 0), gallery, k=3
            )
            assert [x["index"] for x in answers] == expected.indices[0].tolist()
            np.testing.assert_allclose(
                [x["cosine"] for x in answers], expected.scores[0].tolist(), atol=2e-6
            )
        assert list(describe.rank(predictor, sentences, waveform=pcm, top=1)) == ["audio"]
        assert list(describe.rank(predictor, sentences, pixels=img, top=1)) == ["rgb"]
        with pytest.raises(ValueError, match="distinct"):
            describe.rank(predictor, ["A Cat", "a    cat "], pixels=img)
        with pytest.raises(ValueError, match="Provide one"):
            describe.rank(predictor, sentences)
        with pytest.raises(ValueError, match="positive"):
            describe.rank(predictor, sentences, waveform=pcm, top=0)


def test_wav_checks_and_scaling(tmp_path):
    path = tmp_path / "clip.wav"
    samples = np.array([-32768, 0, 32767] * 200, dtype="<i2")
    for rate in [16000, 44100]:
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, rate, 0, "NONE", "NONE"))
            out.writeframes(samples.tobytes())
        if rate == 16000:
            np.testing.assert_array_equal(describe.audio(path).numpy(), samples[None] / 32768.0)
        else:
            with pytest.raises(ValueError, match="16 kHz"):
                describe.audio(path)
    path.write_bytes(b"not wave")
    with pytest.raises(ValueError, match="WAV"):
        describe.audio(path)


def test_cli_photo_matches_caption_preparation(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "test.png"
    data = np.random.default_rng(47).integers(0, 256, size=(91, 152, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), data)
    expected = decode_image(path.read_bytes())[8:72, 8:72]
    np.testing.assert_array_equal(describe.photo(path)[0].numpy(), expected)
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="image"):
        describe.photo(path)


def test_choose_recording_and_report_ties(monkeypatch):
    from types import SimpleNamespace

    torch.manual_seed(314)
    model = FiberJEPA(Config(width=48, depth=1, heads=2, slots=3, latent=24)).eval()
    pred = Predictor(Bundle(model, {}, {}))
    args = SimpleNamespace(
        threads=1,
        image="photo",
        wav=["a", "b"],
        gallery=None,
        candidate=["a ball", "a tree"],
        checkpoint="x",
        sha256="a" * 64,
        device="cpu",
        top=1,
    )
    samples = {"a": torch.randn(1, 3401), "b": torch.randn(1, 28102)}
    monkeypatch.setattr(Predictor, "from_checkpoint", lambda *a, **kw: pred)
    monkeypatch.setattr(describe, "photo", lambda x: torch.zeros(1, 64, 64, 3, dtype=torch.uint8))
    monkeypatch.setattr(describe, "audio", samples.__getitem__)
    first = describe.run(args)
    assert first["association"]["index"] in (0, 1)
    args.wav.reverse()
    second = describe.run(args)
    assert first["rankings"] == second["rankings"]
    assert first["association"]["index"] != second["association"]["index"]
    args.wav = ["a", "a"]
    result = describe.run(args)
    assert result["association"]["index"] is None
    assert result["rankings"] == {}
