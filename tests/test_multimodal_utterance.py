"""A full sentence must survive segmentation and batch padding without leaking metadata."""

import io
import wave

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from experiments.multimodal import spoken_data as corpus
from fiber.multimodal import FiberJEPA, Signal, encode_text
from fiber.multimodal.utterance import UtteranceFeatures, fragments, sentences


def test_text_preserves_bytes_and_existing_predictions():
    a = "go left"
    b = ("árbol ↗ barge on the river " * 12) + "⛄" * 50
    assert b"".join(fragments(b)).decode() == b
    assert all(v.decode() and len(v) <= 96 for v in fragments(b))
    group = sentences([a, b])
    assert group.present[0, :-1].sum() == 0 and group.present[0, -1]
    assert torch.equal(group.values[0, -1], encode_text([a])[0])
    x = FiberJEPA().eval()
    with torch.inference_mode():
        z = x.target({"text": group})
        torch.testing.assert_close(z[:1], x.target({"text": Signal.now(encode_text([a]))}))
        torch.testing.assert_close(z[1:], x.target({"text": sentences([b])}))
    lines = [a, "hello this is a long sentence. " * 7]
    np.testing.assert_array_equal(corpus.encode(lines), sentences(lines).values.numpy())
    with pytest.raises(ValueError):
        sentences([""])


def direct(x, op):
    power = (
        torch.stft(
            x, 512, hop_length=160, win_length=400, window=op.bank.window, return_complex=True
        )
        .abs()
        .square()
    )
    mel = (op.bank.filters @ power).clamp_min(1e-7).log()
    y = F.interpolate(mel[None], size=256, mode="linear", align_corners=False)[0]
    y = (y - y.mean()) / y.std(correction=0).clamp_min(0.1)
    return (y.clamp(-3, 3) * 42.5 + 127.5).round().byte()


def test_whole_recording_matches_full_spectrogram_with_padding():
    torch.manual_seed(3707)
    op = UtteranceFeatures()
    lengths = torch.tensor([160, 257, 2151, 48000, 71291])
    x = torch.rand(len(lengths), int(lengths.max())) * 2 - 1
    x[torch.arange(x.size(1))[None] >= lengths[:, None]] = torch.nan
    with pytest.raises(ValueError):
        op(x, lengths)
    z = op(x[1:], lengths[1:])
    assert z.shape == (4, 4, 64, 64) and z.dtype == torch.uint8
    for i, y in enumerate(z):
        v = x[i + 1, : lengths[i + 1]]
        expected = direct(v, op)
        torch.testing.assert_close(
            y.transpose(0, 1).flatten(1).float(), expected.float(), rtol=0, atol=1
        )
    assert (op(torch.zeros(1, 6400)) == 128).all()
    x[2, 0] = torch.nan
    with pytest.raises(ValueError):
        op(x[1:], lengths[1:])


def test_independent_recording_and_image_ids():
    original = {1: (227, "fiverobots")}
    c = {"wav": "wavs/val/01/example_227_1.wav", "text": "FIVE ROBOTS"}
    assert corpus.join(c, 227, original) == (c["wav"], 1, "five robots")
    with pytest.raises(ValueError):
        corpus.join(c, 226, original)
    with pytest.raises(ValueError):
        corpus.join(dict(c, text="many robots"), 227, original)
    with pytest.raises(ValueError):
        corpus.image_id("../not_an_image.jpg")
    rows = [dict(image=f"val2014/COCO_val2014_{i:012d}.jpg") for i in range(24)]
    a = corpus.partition(dict(train=rows[:-4], val=rows[-4:]), count=6)
    b = corpus.partition(dict(train=rows[:-4][::-1], val=rows[-4:]), count=6)
    assert [len(x) for x in a.values()] == [14, 6, 4]
    assert a["dev"] == b["dev"][::-1]
    with pytest.raises(ValueError):
        corpus.partition(dict(train=rows, val=rows[-4:]), count=6)


def test_wave_protocol():
    x = np.arange(4096, dtype="<i2")
    for rate in (16000, 8000):
        f = io.BytesIO()
        with wave.open(f, "wb") as w:
            w.setnchannels(1)
            w.setframerate(rate)
            w.setsampwidth(2)
            w.writeframes(x.tobytes())
        if rate == 16000:
            np.testing.assert_array_equal(x, corpus.waveform(f.getvalue()))
        else:
            with pytest.raises(ValueError):
                corpus.waveform(f.getvalue())
