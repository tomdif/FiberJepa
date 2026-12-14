"""Flickr8k transfer uses the provider's IDs and keeps every query paired."""

import numpy as np
import pytest

from experiments.multimodal import flickr_data as fd
from experiments.multimodal import flickr_report as fr
from experiments.multimodal import spoken_data, spoken_eval, spoken_keys


def test_caption_and_recording_join():
    names = ["12_aa.jpg", "13_bb.jpg"]
    lines = [f"{n}#{i}\tA dog-AND cat {i} !" for n in names for i in range(5)]
    ids, txt = fd.captions(["other.jpg.1#0\tOther", *lines[::-1]], names)
    assert ids[6] == ("13_bb.jpg", 1)
    assert np.array_equal(txt[6], spoken_data.encode(["a dog and cat 1"])[0])
    for invalid in (lines[:-1], lines + [lines[3]]):
        with pytest.raises(ValueError):
            fd.captions(invalid, names)
    info = {
        "wav2capt.txt": [f"{j}.wav {n} #{i}" for j, (n, i) in reversed(list(enumerate(ids)))],
        "wav2spk.txt": [f"{i}.wav {3 * i + 1}" for i in range(len(ids))],
    }
    files, people = fd.links(info, ids)
    assert files[6] == "6.wav" and people[6] == 19
    info["wav2spk.txt"][1] = info["wav2spk.txt"][0]
    with pytest.raises(ValueError, match="Duplicate"):
        fd.links(info, ids)


def test_overlap_does_not_count_padding_or_border_changes():
    text = spoken_data.encode(["a dog", "two kids", "a dog"])
    other = np.pad(text[:1], [(0, 0), (4, 0), (0, 0)])
    matched, repeats = fd.overlap(text, other, "text")
    assert matched.tolist() == [True, False, True] and repeats == 1
    reference = np.ones((1, 80, 80, 3), np.uint8)
    external = reference.copy()
    external[:, 0] = 2
    assert fd.overlap(external, reference, "crop")[0].all()
    assert not fd.overlap(external, reference, "rgb")[0].any()
    photos = [dict(id=1, flickr_url="https://example.org/77/12099_aa_z.jpg"), dict(id=2)]
    assert fd.flickr_numbers(photos, {1}) == {1: 12099}


def test_speaker_and_image_sensitivity_are_separate():
    owner = np.repeat(np.arange(12), 5)
    speaker = np.arange(60) % 7
    text = np.arange(60)
    d = dict(
        owner=owner,
        phrase=text,
        shared=np.zeros(60, bool),
        alternate=spoken_eval.replacement(owner, text),
    )
    for key, x, y in fr.sr.TASKS:
        rows, targets, _ = spoken_eval.labels(d, x, y)
        d[key] = np.tile([0, 1, 1], (len(rows), 1))
    info = dict(
        images=12,
        recordings=60,
        unique_text=60,
        text_in_training=0,
        keys=spoken_keys.identity(d),
        speakers=7,
        speaker_groups=spoken_data.identity(speaker),
    )
    assert len(fr.check(d, speaker, info)) == 21
    counts = fr.paired(d, d, speaker, draws=50)
    for name, n in (("recordings", 12), ("speaker", 7)):
        assert counts[name]["predict_audio_to_rgb"]["units"] == n
    assert "predict_rgb_to_audio" not in counts["speaker"]
    with pytest.raises(ValueError, match="speakers"):
        fr.check(d, speaker[::-1], info)
