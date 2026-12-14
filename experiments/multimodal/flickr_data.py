"""Prepare the original Flickr8k test partition as an external gallery.

The corpus and all converted media stay local. Read archive members in memory
and never write a path supplied by a data source. No training split is built.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal.utterance import SEGMENTS, UtteranceFeatures

from . import audit, spoken, spoken_keys, tables
from . import spoken_data as sd
from .download import digest, fetch
from .robot_data import ensure

ROOT = Path("scratch/flickr")
SOURCE = Path("sources/flickr")
PIN = audit.PAPER / "flickr_sources.json"
INDEX = audit.PAPER / "flickr.json"
PICTURES = "Flickr8k_Dataset.zip"
TEXT = "Flickr8k_text.zip"
RECORDINGS = "flickr_audio.tar.gz"


def normalize(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def captions(rows, images):
    """Skip entries outside the split, including the extra image with a .jpg.1 suffix."""
    wanted = set(images)
    found = {}
    for row in rows:
        name, rest = row.split("#", 1)
        if name not in wanted:
            continue
        num, text = rest.split("\t", 1)
        value = normalize(text)
        ensure(
            num in "01234" and len(num) == 1 and value and text.isascii(), "Caption number or text"
        )
        key = (name, int(num))
        ensure(key not in found, "Duplicate caption")
        found[key] = value
    ordered = [(name, i) for name in images for i in range(5)]
    ensure(len(found) == len(ordered), "Missing Flickr captions")
    return ordered, sd.encode([found[k] for k in ordered])


def visual(source):
    with zipfile.ZipFile(source / TEXT) as z:
        images = z.read("Flickr_8k.testImages.txt").decode().split()
        ensure(
            len(images) == len(set(images)) == 1000
            and all(re.fullmatch(r"[0-9]+_[a-zA-Z0-9_]+\.jpg", n) for n in images),
            "Image split",
        )
        ids, text = captions(z.read("Flickr8k.token.txt").decode().splitlines(), images)
    with zipfile.ZipFile(source / PICTURES) as z:
        values = [sd.decode_image(z.read("Flicker8k_Dataset/" + image)) for image in images]
    return images, np.stack(values), ids, text


def mapping(archive):
    info = {}
    with tarfile.open(archive, "r|gz", bufsize=1 << 20) as f:
        for obj in f:
            key = obj.name.removeprefix("flickr_audio/")
            if key in ("wav2spk.txt", "wav2capt.txt"):
                ensure(
                    key not in info and obj.isfile() and obj.size < 5_000_000, "Bad recording map"
                )
                info[key] = f.extractfile(obj).read().decode("ascii").splitlines()
                if len(info) == 2:
                    break
    ensure(len(info) == 2, "Missing recording map")
    return info


def links(info, ids):
    names = {}
    speakers = {}
    for row in info["wav2capt.txt"]:
        wave, image, number = row.split()
        key = (image, int(number.removeprefix("#")))
        ensure(key not in names and wave.endswith(".wav") and "/" not in wave, "Recording identity")
        names[key] = wave
    for row in info["wav2spk.txt"]:
        wave, speaker = row.split()
        ensure(wave not in speakers, "Duplicate speaker record")
        speakers[wave] = int(speaker)
    ensure(
        len(names) == len(set(names.values())) == len(speakers)
        and set(names.values()) == speakers.keys(),
        "Speaker mapping",
    )
    ensure(set(ids) <= names.keys(), "No recording for caption")
    files = [names[key] for key in ids]
    return files, np.array([speakers[k] for k in files], np.int32)


def sounds(source, ids):
    archive = source / RECORDINGS
    info = mapping(archive)
    ensure(all(len(v) == 40000 for v in info.values()), "Incomplete recording collection")
    files, people = links(info, ids)
    needed = {"flickr_audio/wavs/" + f: i for i, f in enumerate(files)}
    ensure(len(needed) == len(ids), "Repeated waveform")
    audio = np.empty((len(ids), SEGMENTS, 64, 64), np.uint8)
    module = UtteranceFeatures().eval()
    batch = []
    samples = silence = 0
    with tarfile.open(archive, "r|gz", bufsize=1 << 20) as f:
        for obj in f:
            if obj.name not in needed:
                continue
            i = needed.pop(obj.name)
            ensure(obj.isfile() and 0 < obj.size < 8_000_000, "Waveform length")
            pcm = sd.waveform(f.extractfile(obj).read())
            samples += len(pcm)
            silence += int(not pcm.any())
            batch.append(("test", i, pcm))
            if len(batch) == 512:
                sd.convert(batch, module, {"test": audio})
                batch.clear()
    ensure(not needed, "Missing recording")
    if batch:
        sd.convert(batch, module, {"test": audio})
    return audio, people, dict(samples=samples, digital_silence=silence)


def signature(values, kind):
    if kind == "text":
        # Nonzero bytes encode the original sentence. Ignore only storage padding.
        return values.tobytes().replace(b"\x00", b"")
    if kind == "crop":
        values = values[8:72, 8:72]
    return hashlib.sha256(values.tobytes()).digest()


def overlap(external, reference, kind):
    keys = [signature(row, kind) for row in external]
    candidates = set(keys)
    matches = set()
    for row in reference:
        key = signature(row, kind)
        if key in candidates:
            matches.add(key)
    return np.array([k in matches for k in keys], bool), len(keys) - len(candidates)


def flickr_numbers(annotations, allowed):
    """The same photograph can have two filenames when downloaded at different sizes."""
    sources = {}
    for photo in annotations:
        if photo["id"] in allowed:
            basename = photo["flickr_url"].split("/")[-1]
            token = basename.partition("_")[0]
            ensure(token.isdigit(), "No Flickr number")
            sources[photo["id"]] = int(token)
    return sources


def compare_images(path, links, photos):
    ensure(digest(path) == audit.record(sd.PIN)[sd.ANNOTATIONS]["sha256"], "Annotation file")
    with np.load(links, allow_pickle=False) as d:
        training = set(map(int, d["image"]))
    found = {}
    with zipfile.ZipFile(path) as z:
        for s in ("train2014", "val2014"):
            records = json.loads(z.read("annotations/captions_" + s + ".json"))["images"]
            match = flickr_numbers(records, training)
            ensure(not found.keys() & match.keys(), "Repeated image ID")
            found.update(match)
    ensure(found.keys() == training, "Unidentified photographs")
    existing = set(found.values())
    return sum(int(p.split("_")[0]) in existing for p in photos)


def prepare(a):
    pin = audit.record(PIN)
    ensure(set(pin) == {RECORDINGS, TEXT, PICTURES}, "Incomplete sources")
    for name, spec in pin.items():
        fetch((spec["url"], a.source / name, spec["bytes"], spec["sha256"]), check=not a.download)
    original = a.spoken / "train"
    for name, sha in audit.record(sd.INDEX)["splits"]["train"]["files"].items():
        ensure(digest(original / name) == sha, "Different SpokenCOCO training set")
    images, rgb, ids, text = visual(a.source)
    id_overlap = compare_images(a.annotations, original / "links.npz", images)
    print("Matched COCO identifiers", id_overlap, flush=True)
    audio, people, stats = sounds(a.source, ids)
    owner = np.repeat(np.arange(len(images), dtype=np.int32), 5)
    arrays = dict(rgb=rgb, text=text, audio=audio)
    duplicates = {}
    matches = {}
    for k in ("text", "rgb", "crop", "audio"):
        source = "rgb" if k == "crop" else k
        known, duplicates[k] = overlap(
            arrays[source],
            np.load(original / (source + ".npy"), mmap_mode="r", allow_pickle=False),
            k,
        )
        matches[k] = int(known.sum())
        if k == "text":
            shared = known
    phrase = spoken.labels(text)
    evidence = spoken_keys.identity(dict(owner=owner, phrase=phrase, shared=shared))
    arrays.update(owner=owner, shared=shared, speaker=people)
    a.out.mkdir(exist_ok=True, parents=True)
    for name, values in arrays.items():
        with (a.out / (name + ".npy")).open("xb") as f:
            np.save(f, values, allow_pickle=False)
    details = dict(
        source=digest(PIN),
        training=digest(sd.INDEX),
        images=len(rgb),
        recordings=len(owner),
        speakers=len(np.unique(people)),
        speaker_groups=sd.identity(np.unique(people, return_inverse=True)[1]),
        unique_text=len(np.unique(phrase)),
        text_in_training=matches["text"],
        photo_id_in_training=id_overlap,
        duplicates=duplicates,
        match_training=matches,
        text_chunks=text.shape[1],
        multiple=int(text[:, :-1].any((1, 2)).sum()),
        **stats,
        keys=evidence,
        files={name: digest(a.out / (name + ".npy")) for name in arrays},
    )
    if a.record:
        ensure(not INDEX.exists(), "An external index already exists")
    tables.setfile(INDEX, details, a.record)
    print("Prepared Flickr8k test", digest(INDEX), flush=True)


def load(root):
    info = audit.record(INDEX)
    ensure(
        info["source"] == digest(PIN) and info["training"] == digest(sd.INDEX), "Different corpus"
    )
    arrays = {}
    for key, sha in info["files"].items():
        ensure(key in {"owner", "text", "rgb", "audio", "shared", "speaker"}, "Unknown input")
        path = root / (key + ".npy")
        ensure(digest(path) == sha, "Different gallery file")
        arrays[key] = np.load(path, allow_pickle=False, mmap_mode="r")
    arrays["phrase"] = spoken.labels(arrays["text"])
    ensure(spoken_keys.identity(arrays) == info["keys"], "Unexpected groups")
    speaker = arrays.pop("speaker")
    return spoken.Corpus(split="test", **arrays), speaker


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--spoken", type=Path, default=sd.ROOT)
    p.add_argument("--annotations", type=Path, default=sd.SOURCE / sd.ANNOTATIONS)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--record", action="store_true")
    p.add_argument("--download", action="store_true")
    torch.set_num_threads(1)
    prepare(p.parse_args())
