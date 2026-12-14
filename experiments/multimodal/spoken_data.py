"""Join every SpokenCOCO recording to an MS COCO caption and photograph.

No member of either archive is extracted by filename. Image IDs and text
are checked against the independent annotations. The released index contains
counts and digests. Keep the numeric packs and source recordings locally.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tarfile
import wave
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal.utterance import SEGMENTS, UtteranceFeatures, fragments

from .download import digest
from .robot_data import ensure, store

ROOT = Path("scratch/spoken")
SOURCE = Path("sources/spoken")
PAPER = Path("benchmarks/multimodal")
PIN = PAPER / "spoken_sources.json"
INDEX = PAPER / "spoken.json"
AUDIO = "SpokenCOCO.tar.gz"
ANNOTATIONS = "annotations_trainval2014.zip"
SPLITS = ("train", "dev", "val")
DEV = 1024
SIZE = 80
EXPECTED = {"train": (118287, 592187), "val": (5000, 25035)}


def image_id(name):
    parts = name.split("/")
    ensure(len(parts) == 2 and parts[0] in ("train2014", "val2014"), "Bad image path")
    match = re.fullmatch("COCO_" + parts[0] + r"_([0-9]{12})\.jpg", parts[1])
    ensure(match is not None, "Bad COCO identifier")
    return int(match[1])


def words(s):
    return " ".join(s.lower().split())


def canonical(s):
    # The supplied transcriptions use upper case and omit punctuation.
    return re.sub("[^0-9a-z]", "", s.lower())


def check(root, *, download=False):
    files = json.loads(PIN.read_text())
    for filename, spec in files.items():
        path = root / filename
        if download and not path.exists():
            import subprocess

            root.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(path.suffix + ".partial")
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "5",
                    "--continue-at",
                    "-",
                    "--output",
                    str(tmp),
                    spec["url"],
                ],
                check=True,
            )
            ensure(tmp.stat().st_size == spec["bytes"] and digest(tmp) == spec["sha256"], filename)
            tmp.rename(path)
        ensure(path.stat().st_size == spec["bytes"] and digest(path) == spec["sha256"], filename)
        print("Verified", filename, flush=True)


def descriptions(path):
    captions = {}
    with zipfile.ZipFile(path) as z:
        for part in ("val", "train"):
            raw = json.loads(z.read(f"annotations/captions_{part}2014.json"))
            for r in raw["annotations"]:
                idx = r["id"]
                ensure(idx not in captions, "Repeated caption id")
                captions[idx] = (r["image_id"], canonical(r["caption"]))
    ensure(len(captions) == 616767, "Unexpected COCO caption count")
    return captions


def catalog(path):
    sections = {}
    with tarfile.open(path, "r|gz", bufsize=1 << 20) as archive:
        for member in archive:
            if not member.name.endswith(".json"):
                continue
            ensure(member.isfile() and member.size < 250_000_000, "Unexpected metadata")
            name = member.name.rsplit("_", 1)[-1].split(".")[0]
            ensure(name in EXPECTED and name not in sections, "Unrecognized split")
            rows = json.load(archive.extractfile(member))["data"]
            ensure(
                (len(rows), sum(len(r["captions"]) for r in rows)) == EXPECTED[name], "Wrong counts"
            )
            sections[name] = rows
            if len(sections) == 2:
                break
    ensure(set(sections) == set(EXPECTED), "Missing split")
    return sections


def partition(raw, count=DEV):
    dev = set(
        sorted(
            [r["image"] for r in raw["train"]],
            key=lambda name: hashlib.sha256(("fiber-spoken-306/" + name).encode("ascii")).digest(),
        )[:count]
    )
    parts = {"train": [], "dev": [], "val": raw["val"]}
    for r in raw["train"]:
        parts["dev" if r["image"] in dev else "train"].append(r)
    indices = [image_id(row["image"]) for group in parts.values() for row in group]
    ensure(len(dev) == count and len(indices) == len(set(indices)), "Image overlap")
    return parts


def join(caption, expected, original):
    key = caption["wav"]
    image, idx = key.removesuffix(".wav").rsplit("_", 2)[-2:]
    src = original.get(int(idx))
    ensure(
        src is not None and src[0] == expected == int(image), "Incorrect recording-to-image join"
    )
    text = words(caption["text"])
    ensure(text and text.isascii() and src[1] == canonical(text), "Transcript mismatch")
    ensure(key.startswith("wavs/") and key.endswith(".wav"), "Invalid recording")
    return key, int(idx), text


def encode(lines):
    groups = [fragments(line) for line in lines]
    t = max(map(len, groups))
    result = np.zeros((len(groups), t, 96), np.uint8)
    for i, group in enumerate(groups):
        for j, x in enumerate(group, t - len(group)):
            result[i, j, : len(x)] = np.frombuffer(x, np.uint8) + 1
    return result


def identity(rows):
    return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


def prepare_index(source, out):
    parts = partition(catalog(source / AUDIO))
    originals = descriptions(source / ANNOTATIONS)
    images = {}
    recordings = {}
    file_names = set()
    ids = set()
    train_speakers = set()
    train_text = set()
    metadata = {}
    for name, group in parts.items():
        folder = out / name
        folder.mkdir(exist_ok=True, parents=True)
        image = []
        links = []
        annotations = []
        text = []
        people = []
        for i, row in enumerate(group):
            filename = row["image"]
            ix = image_id(filename)
            images[filename] = (name, i)
            image.append(ix)
            ensure(bool(row["captions"]), "Missing recording")
            for c in row["captions"]:
                key, caption, phrase = join(c, ix, originals)
                ensure(key not in recordings and c["uttid"] not in file_names, "Duplicate waveform")
                file_names.add(c["uttid"])
                recordings[key] = (name, len(links))
                ids.add(caption)
                links.append(i)
                annotations.append(caption)
                text.append(phrase)
                people.append(c["speaker"])
        chunks = encode(text)
        t = folder / "text.npy"
        with t.open("xb") as f:
            np.save(f, chunks, allow_pickle=False)
        # Retain the two overlap flags for additional sensitivity analyses.
        overlap = np.array([s in train_text for s in text])
        familiar = np.array([p in train_speakers for p in people])
        _, codes = np.unique(people, return_inverse=True)
        store(
            folder / "links.npz",
            image=np.asarray(image, np.int32),
            caption=np.asarray(annotations, np.int32),
            owner=np.asarray(links, np.int32),
            shared=overlap,
            known=familiar,
            speaker=codes.astype(np.int32),
        )
        if name == "train":
            train_speakers.update(people)
            train_text.update(text)
        metadata[name] = dict(
            images=len(group),
            recordings=len(text),
            speakers=len(set(people)),
            unique_text=len(set(text)),
            repeated_annotations=len(text) - len(set(annotations)),
            training_speakers=len(set(people) & train_speakers) if name != "train" else 0,
            familiar=int(familiar.sum()),
            text_in_training=int(overlap.sum()),
            text_chunks=chunks.shape[1],
            multiple=int((chunks[:, :-1] != 0).any((1, 2)).sum()),
            image_digest=identity(image),
            caption_digest=identity(annotations),
        )
        print(name, metadata[name], flush=True)
    ensure(
        len(images) == 123287 and len(recordings) == 617222 and ids == set(originals),
        "Incomplete join",
    )
    return metadata, images, recordings


def create(out, sizes, name, shape):
    files = {}
    for s, n in sizes.items():
        path = out / s / (name + ".npy")
        ensure(not path.exists(), "Choose a fresh destination")
        files[s] = np.lib.format.open_memmap(path, "w+", dtype=np.uint8, shape=(n, *shape))
    return files


def decode_image(encoded):
    import cv2

    x = cv2.imdecode(
        np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    ensure(x is not None and x.ndim == 3, "Cannot read photo")
    return cv2.resize(x, (SIZE, SIZE), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()


def photos(source, out, metadata, paths, workers):
    import cv2

    cv2.setNumThreads(1)
    arrays = create(out, {k: v["images"] for k, v in metadata.items()}, "rgb", (SIZE, SIZE, 3))
    touched = set()
    hashes = {k: [] for k in metadata}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split in ("val2014", "train2014"):
            with zipfile.ZipFile(source / (split + ".zip")) as archive:
                todo = [p for p in archive.namelist() if p.endswith(".jpg")]
                for start in range(0, len(todo), 256):
                    files = todo[start : start + 256]
                    for filename, rgb in zip(
                        files, pool.map(decode_image, map(archive.read, files)), strict=True
                    ):
                        ensure(
                            filename not in touched and filename in paths, "Unexpected photograph"
                        )
                        name, i = paths[filename]
                        arrays[name][i] = rgb
                        hashes[name].append(hashlib.sha256(rgb.tobytes()).digest())
                        touched.add(filename)
            print("Converted", split, len(todo), flush=True)
    ensure(touched == set(paths), "Missing photograph")
    for s, records in hashes.items():
        metadata[s]["duplicate_images"] = len(records) - len(set(records))
        metadata[s]["photograph_in_training"] = (
            len(set(records) & set(hashes["train"])) if s != "train" else 0
        )


def waveform(content):
    with wave.open(io.BytesIO(content), "rb") as f:
        ensure(
            (f.getsampwidth(), f.getframerate(), f.getnchannels(), f.getcomptype())
            == (2, 16000, 1, "NONE"),
            "Must be mono PCM16 at 16 kHz",
        )
        n = f.getnframes()
        x = np.frombuffer(f.readframes(n), dtype="<i2")
        ensure(len(x) == n and n > 256, "Truncated waveform")
    return x


def convert(batch, module, files):
    # Group similar lengths for efficient FFTs. Restore the original order
    # using the explicitly checked recording-to-row identity.
    batch.sort(key=lambda x: len(x[2]))
    for start in range(0, len(batch), 64):
        block = batch[start : start + 64]
        n = [len(row[2]) for row in block]
        pcm = np.zeros((len(block), max(n)), np.int16)
        for i, (_, _, v) in enumerate(block):
            pcm[i, : len(v)] = v
        audio = module(torch.from_numpy(pcm).float() / 32768, torch.tensor(n))
        for (part, i, _), a in zip(block, audio.numpy(), strict=True):
            files[part][i] = a


def recordings(source, out, metadata, expected):
    files = create(
        out, {s: m["recordings"] for s, m in metadata.items()}, "audio", (SEGMENTS, 64, 64)
    )
    module = UtteranceFeatures().eval()
    batch = []
    total = Counter()
    silent = Counter()
    count = 0
    with tarfile.open(source / AUDIO, "r|gz", bufsize=1 << 20) as archive:
        for member in archive:
            if not member.name.endswith(".wav"):
                continue
            name = member.name.removeprefix("SpokenCOCO/")
            ensure(
                name in expected and member.isfile() and member.size < 8_000_000, "Unexpected clip"
            )
            part, i = expected.pop(name)
            x = waveform(archive.extractfile(member).read())
            total[part] += len(x)
            silent[part] += int(not x.any())
            batch.append((part, i, x))
            count += 1
            if len(batch) == 512:
                convert(batch, module, files)
                batch.clear()
            if count % 8192 == 0:
                print("Audio", count, flush=True)
    if batch:
        convert(batch, module, files)
    ensure(
        not expected and count == sum(v["recordings"] for v in metadata.values()), "Missing speech"
    )
    for s in metadata:
        metadata[s]["samples"] = total[s]
        metadata[s]["digital_silence"] = silent[s]


def main(a):
    import cv2

    torch.set_num_threads(a.workers)
    check(a.source, download=a.download)
    info, photos_by_id, audio_by_id = prepare_index(a.source, a.out)
    photos(a.source, a.out, info, photos_by_id, a.workers)
    recordings(a.source, a.out, info, audio_by_id)
    for s, m in info.items():
        m["files"] = {
            k: digest(a.out / s / k) for k in ("links.npz", "text.npy", "rgb.npy", "audio.npy")
        }
    spec = dict(
        source=digest(PIN),
        packages=dict(cv2=cv2.__version__, torch=str(torch.__version__), numpy=np.__version__),
        splits=info,
    )
    if a.record:
        with INDEX.open("x") as f:
            f.write(json.dumps(spec, indent=2, allow_nan=False) + "\n")
    ensure(json.loads(INDEX.read_text())["splits"] == info, "Repacked data differ")
    print("Complete", digest(INDEX), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--download", action="store_true")
    main(parser.parse_args())
