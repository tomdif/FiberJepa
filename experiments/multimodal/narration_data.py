"""Render BridgeData and DROID labels with fixed eSpeak NG voices, for evaluation only."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import wave
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal.utterance import UtteranceFeatures

from . import audit, bridge, bridge_data, bridge_overlap, droid_words
from .download import digest
from .robot_data import ensure

ROOT = Path("scratch/narration")
INDEX = audit.PAPER / "narration.json"
SPEAKERS = ("en-us", "en-gb+f3")
PROBES = (
    "1c61bf1b9a5acf356e0cc76690e4584fbe8df802744d1b1b1380a56a1904ced6",
    "811a1635467f7a021e856d4a31429a97c23be9fdd46659741acc69647417c70f",
)
CORPORA = {"bridge": bridge_data.INDEX, "droid": droid_words.INDEX}
PARTS = ("dev", "test")


def render(line, voice, folder=None):
    """Send normalized text on stdin only. Capture a waveform without audio playback."""
    ensure(
        voice in SPEAKERS and 0 < len(line) < 2048 and "\n" not in line and "\0" not in line,
        "Invalid cue",
    )
    env = os.environ.copy()
    command = ["espeak-ng"]
    if folder:
        libraries = folder.resolve() / "usr/lib/x86_64-linux-gnu"
        env["LD_LIBRARY_PATH"] = str(libraries)
        command = [str(folder.resolve() / "usr/bin/espeak-ng"), "--path=" + str(libraries)]
    result = subprocess.run(
        [*command, "-v", voice, "-s", "175", "--stdout", "--stdin"],
        input=(line + "\n").encode("utf8"),
        env=env,
        capture_output=True,
        timeout=10,
        check=True,
    )
    ensure(not result.stderr, "Unexpected synthesizer warning")
    return result.stdout


def signal(blob):
    from scipy.signal import resample_poly

    # The pipe uses an open-ended RIFF header. Read only the available samples.
    with wave.open(io.BytesIO(blob), "rb") as f:
        ensure(
            (f.getsampwidth(), f.getframerate(), f.getnchannels(), f.getcomptype())
            == (2, 22050, 1, "NONE"),
            "Unexpected TTS stream",
        )
        x = np.frombuffer(f.readframes(min(f.getnframes(), 22050 * 180)), dtype="<i2")
        ensure(len(x) > 512 and np.any(x) and not f.readframes(1), "Truncated or empty utterance")
    return torch.from_numpy(resample_poly(x.astype(np.float64) / 32768.0, 320, 441).astype("<f4"))


def synthesize(words, voice, folder, module):
    rows = []
    for start in range(0, len(words), 32):
        audio = [signal(render(t, voice, folder)) for t in words[start : start + 32]]
        lengths = torch.tensor([len(x) for x in audio])
        pcm = torch.nn.utils.rnn.pad_sequence(audio, batch_first=True)
        rows.append(module(pcm, lengths).numpy())
    return np.concatenate(rows)


def prepare(folder, root, write=False):
    import scipy

    for v, checksum in zip(SPEAKERS, PROBES, strict=True):
        sample = render("please put the cup on the table", v, folder)
        ensure(hashlib.sha256(sample).hexdigest() == checksum, "Synthesis probe changed")
    index = dict(
        speakers=list(SPEAKERS),
        probes=list(PROBES),
        words_per_minute=175,
        script=digest(Path(__file__)),
        frontend=digest(Path("fiber/multimodal/utterance.py")),
        torch=str(torch.__version__),
        numpy=np.__version__,
        scipy=scipy.__version__,
    )
    encoder = UtteranceFeatures().eval()
    for corpus, path in CORPORA.items():
        record = dict(source=digest(path))
        for part in PARTS:
            d = bridge.load(part).clips if corpus == "bridge" else droid_words.load(part)
            words = bridge_overlap.strings(d["text"])
            z = np.stack([synthesize(words, v, folder, encoder) for v in SPEAKERS])
            output = root / corpus / (part + ".npy")
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.exists():
                ensure(
                    np.array_equal(np.load(output, allow_pickle=False), z), "Different narration"
                )
            else:
                with output.open("xb") as f:
                    np.save(f, z, allow_pickle=False)
            # Different spellings may sound the same. Keep all ties during ranking.
            distinct = [len({hashlib.sha256(a.tobytes()).digest() for a in voice}) for voice in z]
            record[part] = dict(sentences=len(words), distinct=distinct, sha256=digest(output))
            print(corpus, part, len(words), distinct, flush=True)
        index[corpus] = record
    if write:
        with INDEX.open("x") as f:
            f.write(json.dumps(index, indent=2) + "\n")
    else:
        old = audit.record(INDEX)
        ensure(
            all(v == old[k] for k, v in index.items() if k not in ("torch", "numpy", "scipy")),
            "Synthesis changed",
        )


def load(corpus, part, root=ROOT):
    meta = audit.record(INDEX)
    ensure(
        corpus in CORPORA
        and part in PARTS
        and meta["script"] == digest(Path(__file__))
        and meta["frontend"] == digest(Path("fiber/multimodal/utterance.py")),
        "Changed narration script",
    )
    ensure(
        meta[corpus]["source"] == digest(CORPORA[corpus])
        and meta["speakers"] == list(SPEAKERS)
        and meta["probes"] == list(PROBES),
        "Changed source",
    )
    info = meta[corpus][part]
    file = root / corpus / (part + ".npy")
    ensure(digest(file) == info["sha256"], "Speech cache mismatch")
    x = np.load(file, allow_pickle=False)
    ensure(
        x.shape == (len(SPEAKERS), info["sentences"], 4, 64, 64) and x.dtype == np.uint8,
        "Invalid bank",
    )
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--folder",
        type=Path,
        help="Optional local extraction of the Ubuntu noble amd64 eSpeak packages",
    )
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    prepare(a.folder, a.output, a.write)
