"""Pack Grabo navigation demonstrations privately. Never export audio or speaker features."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import tarfile
import wave
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch

from fiber.multimodal.utterance import UtteranceFeatures

from . import audit
from .download import digest, fetch
from .robot_data import ensure, store

URL = "https://ftp.esat.kuleuven.be/psi/speech/vrenkens/grabo.tar.gz"
SIZE = 2102543961
HASH = "0fbeb8890035213df873080df20a2b98887e92fe5b0abdfcc72ad0b1a0d387b4"
SOURCE = Path("sources/grabo/grabo.tar.gz")
CACHE = Path("scratch/grabo/features.npz")
INDEX = audit.PAPER / "grabo.json"
PEOPLE = {"support": (2, 3, 4, 6, 7), "dev": (8, 9), "test": (10, 11, 12), "english": (5,)}
ORDER = sum(PEOPLE.values(), ())
LABELS = 24
PER = 12
FILE = re.compile(
    r"grabo/speakers/pp(\d+)/(spchdatadir|framedir)/recording(\d+)/Voice(?:_(\d+))?\.(wav|xml)"
)


def semantics(i):
    """Meaning of commands 1 through 24 from the supplied frame schema."""
    ensure(0 <= i < LABELS, "Invalid navigation label")
    speed = ("fast", "slow")[(i // 3) % 2]
    if i < 12:
        return (
            "move_rel",
            speed,
            ("little", "normal", "alot")[i % 3],
            ("forward", "backward")[i // 6],
        )
    if i < 18:
        return (
            "move_abs",
            speed,
            ("centerx", "left", "right")[i % 3],
            ("centery", "up", "down")[i % 3],
        )
    return ("turn_rel", ("slow", "fast")[(i - 18) // 3], ("south", "east", "west")[i % 3])


def annotation(blob):
    doc = ElementTree.fromstring(blob)
    return tuple(e.text.strip() for e in doc.iter() if e.text and e.text.strip())


def signal(blob):
    from scipy.signal import resample_poly

    with wave.open(io.BytesIO(blob), "rb") as w:
        ensure(
            (w.getsampwidth(), w.getframerate(), w.getnchannels(), w.getcomptype())
            == (2, 44100, 2, "NONE"),
            "Unknown PCM",
        )
        n = w.getnframes()
        z = np.frombuffer(w.readframes(n), dtype="<i2")
        ensure(len(z) == n * 2 and 1000 < n < 44100 * 30 and np.any(z), "Bad waveform")
        mono = z.reshape(n, 2).mean(1) / 32768
        return resample_poly(mono, 160, 441).astype("<f4")


def rows():
    return np.array(
        [(i, j, k) for i in range(len(ORDER)) for j in range(LABELS) for k in range(PER)],
        dtype="<i2",
    )


def prepare(path, cache, download):
    """The tar is read as a stream. No pathname in it is used as a destination."""
    import scipy

    fetch((URL, path, SIZE, HASH), not download)
    data, meaning = {}, {}
    with tarfile.open(path, "r|gz") as src:
        for item in src:
            match = FILE.fullmatch(item.name)
            if not (item.isfile() and match):
                continue
            pp, folder, group, r, ext = match.groups()
            i, j, k = int(pp), int(group) - 1, int(r or "0")
            if not (i in ORDER and 0 <= j < LABELS):
                continue
            key = i, j, k
            ensure(item.size < 6000000, "Unexpected size")
            blob = src.extractfile(item).read()
            if folder == "spchdatadir":
                ensure(ext == "wav" and key not in data, "Duplicate utterance")
                data[key] = signal(blob)
            else:
                ensure(ext == "xml" and key not in meaning, "Duplicate frame")
                meaning[key] = annotation(blob)
    ensure(data.keys() == meaning.keys(), "Missing command or audio")
    ensure(
        all(v == semantics(j) for (_, j, _), v in meaning.items()),
        "Inconsistent command definition",
    )
    take = []
    counts = []
    for i in ORDER:
        for j in range(LABELS):
            pool = sorted(k for k in data if k[:2] == (i, j))
            counts.append(len(pool))
            ensure(len(pool) >= PER, "Too few matched repetitions")
            take.extend(pool[:PER])
    ensure(len(take) == len(rows()), "Wrong selection")
    ensure(
        len({hashlib.sha256(data[k].tobytes()).digest() for k in take}) == len(take),
        "Repeated waveform",
    )
    features = np.empty((len(take), 4, 64, 64), dtype=np.uint8)
    encoder = UtteranceFeatures().eval()
    order = sorted(range(len(take)), key=lambda k: len(data[take[k]]))
    for start in range(0, len(take), 32):
        batch = order[start : start + 32]
        waves = [torch.from_numpy(data[take[i]]) for i in batch]
        lengths = torch.tensor([len(x) for x in waves])
        audio = torch.nn.utils.rnn.pad_sequence(waves, batch_first=True)
        features[batch] = encoder(audio, lengths).numpy()
    store(cache, audio=features, rows=rows())
    return dict(
        archive=HASH,
        bytes=SIZE,
        total=len(data),
        minimum=min(counts),
        maximum=max(counts),
        repetitions=PER,
        labels=LABELS,
        partitions={s: len(group) * LABELS * PER for s, group in PEOPLE.items()},
        features=hashlib.sha256(features.tobytes()).hexdigest(),
        layout=hashlib.sha256(rows().tobytes()).hexdigest(),
        software=dict(torch=str(torch.__version__), scipy=scipy.__version__, numpy=np.__version__),
        packing=digest(Path(__file__)),
        transform=digest(Path("fiber/multimodal/utterance.py")),
    )


def load(cache=CACHE):
    meta = audit.record(INDEX)
    d = audit.arrays(cache)
    z = d["audio"]
    ensure(
        meta["archive"] == HASH
        and meta["packing"] == digest(Path(__file__))
        and meta["transform"] == digest(Path("fiber/multimodal/utterance.py")),
        "Unregistered packing",
    )
    ensure(
        z.shape == (len(rows()), 4, 64, 64)
        and z.dtype == np.uint8
        and np.array_equal(d["rows"], rows()),
        "Invalid audio blocks",
    )
    ensure(
        hashlib.sha256(z.tobytes()).hexdigest() == meta["features"]
        and hashlib.sha256(rows().tobytes()).hexdigest() == meta["layout"],
        "Cache changed",
    )
    return z


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument(
        "--download",
        action="store_true",
        help="Read the KU Leuven terms before downloading. Keep all recordings and features private.",
    )
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    record = prepare(a.source, a.cache, a.download)
    if a.write:
        INDEX.parent.mkdir(parents=True, exist_ok=True)
        with INDEX.open("x") as f:
            f.write(json.dumps(record, indent=2) + "\n")
    load(a.cache)
    print(record["partitions"])
