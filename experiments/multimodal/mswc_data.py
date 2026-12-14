"""Pack validated English single-word excerpts for the external direction test.

Input: MLCommons Multilingual Spoken Words Corpus, English test partition (CC BY 4.0).
Read the seven available keywords only. No files from inside the tarballs are extracted.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal.features import SpeechFeatures

from . import mswc_source as source
from .download import digest
from .robot_data import ensure, store

WORDS = ("right", "left", "down", "up", "east", "west", "south", "north")
EXPECTED = (756, 561, 871, 0, 278, 276, 374, 370)
INDEX = source.PIN.with_name("mswc.json")
DEST = Path("scratch/mswc/test.npz")


def metadata(path):
    found = {}
    speakers = {}
    skip = 0
    with tarfile.open(path, mode="r:gz") as f:
        for entry in f:
            if entry.name != "test.csv":
                continue
            ensure(entry.isfile() and entry.size < 200_000_000, "Invalid split")
            with io.TextIOWrapper(f.extractfile(entry), encoding="utf-8") as text:
                rows = csv.reader(text)
                ensure(
                    next(rows) == ["LINK", "WORD", "VALID", "SPEAKER", "GENDER"], "Unknown schema"
                )
                for index, (link, word, valid, person, _) in enumerate(rows):
                    if word not in WORDS:
                        continue
                    if valid != "True":
                        skip += 1
                        continue
                    name = Path(link).stem
                    key = word + "_" + name + ".opus"
                    ensure(
                        key not in found and person not in ("", "NA"),
                        "Ambiguous clip or missing group",
                    )
                    found[key] = (
                        index,
                        WORDS.index(word),
                        speakers.setdefault(person, len(speakers)),
                    )
            break
    ensure(skip == 1 and len(found) == sum(EXPECTED), "Unexpected English subset")
    return found


def decode(payload):
    import av

    transform = av.AudioResampler(format="flt", layout="mono", rate=16000)
    frames = []
    with av.open(io.BytesIO(payload), mode="r") as f:
        ensure(len(f.streams.audio) == 1 and len(f.streams) == 1, "Expected one audio stream")
        for frame in f.decode(audio=0):
            frames.extend(transform.resample(frame))
        frames.extend(transform.resample(None))
    x = np.concatenate([v.to_ndarray().flatten() for v in frames])
    ensure(
        len(x) > 0 and len(x) <= 32000 and np.isfinite(x).all(),
        "Unexpected excerpt duration or samples",
    )
    y = np.zeros(16000, dtype=np.float32)
    i, j = max(0, (len(x) - len(y)) // 2), max(0, (len(y) - len(x)) // 2)
    n = min(len(x), len(y))
    y[j : j + n] = x[i : i + n]
    return y, len(x)


def build(root, out, write):
    import av

    torch.set_num_threads(1)
    source.run(root)
    items = list(source.catalog(root))
    lookup = metadata(items[0][1])
    hits = {}
    for _, path, _, _ in items[1:]:
        with tarfile.open(path, mode="r|gz") as f:
            for member in f:
                key = member.name
                if key not in lookup:
                    continue
                ensure(
                    member.isfile() and member.size <= 128_000 and key not in hits,
                    "Invalid excerpt",
                )
                hits[key] = decode(f.extractfile(member).read())
        print(path.name, len(hits), flush=True)
    ensure(hits.keys() == lookup.keys(), "Missing clip")
    ids = np.asarray(list(lookup.values()), dtype=np.int32)
    row, label, group = ids.T
    counts = np.bincount(label, minlength=len(WORDS))
    np.testing.assert_array_equal(counts, EXPECTED)
    samples = np.stack([hits[k][0] for k in lookup])
    n = np.asarray([hits[k][1] for k in lookup])
    extractor = SpeechFeatures()
    audio = np.concatenate([extractor(v).numpy() for v in torch.from_numpy(samples).split(128)])
    store(out, audio=audio, label=label, group=group, row=row)
    summary = dict(
        source=digest(source.PIN),
        pack=digest(out),
        code=digest(__file__),
        words=list(WORDS),
        counts=counts.tolist(),
        groups=int(len(np.unique(group))),
        groups_direction=int(len(np.unique(group[label < 4]))),
        groups_compass=int(len(np.unique(group[label >= 4]))),
        skipped_invalid=1,
        samples16k=[int(n.min()), int(n.max())],
        zero=int((np.abs(samples).max(1) == 0).sum()),
        audio_unique=len(np.unique(audio.reshape(len(audio), -1), axis=0)),
        versions=dict(av=av.__version__, numpy=np.__version__, torch=str(torch.__version__)),
    )
    if write:
        ensure(not INDEX.exists(), "Index already recorded")
        INDEX.write_text(json.dumps(summary, indent=2) + "\n")
    ensure(json.loads(INDEX.read_text()) == summary, "Different repack")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=source.SOURCE)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    build(a.source, a.out, a.write)
