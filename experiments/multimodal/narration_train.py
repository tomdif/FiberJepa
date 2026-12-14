"""Make two voiced readings of each Bridge training sentence. No evaluation recordings."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal.utterance import UtteranceFeatures

from . import audit, bridge, bridge_data, bridge_overlap, narration_data
from .download import digest
from .robot_data import ensure

VOICES = ("en-gb+f2", "en-us+m3")
PROBES = (
    "9b995484d41a74648b74feaa14baa268d7df3dbd2bb589b6476a2d84bf872f8d",
    "2898af585ea97e2a458525506492940abc22d921259c2d895b520849bf7fac12",
)
INDEX = audit.PAPER / "narration_train.json"
DEST = Path("scratch/narration/bridge/train.npy")


def wave(text, voice, folder):
    ensure(
        voice in VOICES and 0 < len(text) < 2048 and "\n" not in text and "\0" not in text,
        "Invalid training prompt",
    )
    env = os.environ.copy()
    cmd = ["espeak-ng"]
    if folder:
        lib = folder.resolve() / "usr/lib/x86_64-linux-gnu"
        env["LD_LIBRARY_PATH"] = str(lib)
        cmd = [str(folder.resolve() / "usr/bin/espeak-ng"), "--path=" + str(lib)]
    response = subprocess.run(
        [*cmd, "-v", voice, "-s", "160", "--stdout", "--stdin"],
        input=(text + "\n").encode("utf8"),
        env=env,
        capture_output=True,
        timeout=10,
        check=True,
    )
    ensure(not response.stderr, "Unexpected synthesizer warning")
    return response.stdout


def build(folder, dest, workers, write):
    import scipy

    ensure(1 <= workers <= 32, "Invalid synthesis settings")
    ensure(not set(VOICES).intersection(narration_data.SPEAKERS), "Repeated voice")
    for voice, test in zip(VOICES, PROBES, strict=True):
        v = wave("please put the cup on the table", voice, folder)
        ensure(hashlib.sha256(v).hexdigest() == test, "Changed synthesizer")
    ds = bridge.load("train")
    text = bridge_overlap.strings(ds.clips["text"])
    ensure(
        len(text) == audit.record(bridge_data.INDEX)["train"]["sentences"],
        "Training gallery changed",
    )
    module = UtteranceFeatures().eval()
    dest.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = dest.with_suffix(".progress")
    temp = dest.with_suffix(".part")
    shape = (len(text), len(VOICES), 4, 64, 64)
    source = dict(
        source=digest(bridge_data.INDEX),
        sentences=len(text),
        shape=list(shape),
        voices=list(VOICES),
        speed=160,
        probes=list(PROBES),
        script=digest(Path(__file__)),
        decoder=digest(Path(narration_data.__file__)),
        frontend=digest(Path("fiber/multimodal/utterance.py")),
    )
    ensure(not (write and dest.exists()), "Cannot register existing output")
    if not dest.exists():
        if checkpoint.exists():
            progress = audit.record(checkpoint)
            ensure(progress["source"] == source, "Stale progress")
            begin = progress["next"]
            frames = np.load(temp, mmap_mode="r+", allow_pickle=False)
            ensure(
                frames.shape == shape and frames.dtype == np.uint8 and 0 <= begin <= len(text),
                "Interrupted pack",
            )
        else:
            begin = 0
            frames = np.lib.format.open_memmap(temp, mode="w+", dtype=np.uint8, shape=shape)

        def convert(pair):
            word, voice = pair
            return narration_data.signal(wave(word, voice, folder))

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i in range(begin, len(text), 128):
                block = text[i : i + 128]
                pairs = [(line, v) for line in block for v in VOICES]
                samples = list(pool.map(convert, pairs))
                order = sorted(range(len(samples)), key=lambda j: len(samples[j]))
                out = frames[i : i + len(block)].reshape(len(pairs), 4, 64, 64)
                for j in range(0, len(pairs), 32):
                    ids = order[j : j + 32]
                    x = [samples[t] for t in ids]
                    n = torch.tensor([len(t) for t in x])
                    out[ids] = module(
                        torch.nn.utils.rnn.pad_sequence(x, batch_first=True), n
                    ).numpy()
                frames.flush()
                task = checkpoint.with_suffix(".new")
                task.write_text(json.dumps(dict(source=source, next=i + len(block))))
                task.replace(checkpoint)
                if i % 512 == 0 or i + len(block) == len(text):
                    print(i + len(block), len(text), flush=True)
        del frames
        temp.rename(dest)
        checkpoint.unlink()
    new = dict(**source, sha256=digest(dest))
    if write:
        with INDEX.open("x") as f:
            f.write(
                json.dumps(
                    dict(
                        **new,
                        torch=str(torch.__version__),
                        numpy=np.__version__,
                        scipy=scipy.__version__,
                    ),
                    indent=2,
                )
                + "\n"
            )
    ensure(all(audit.record(INDEX)[k] == v for k, v in new.items()), "Training narration mismatch")
    print(new["sha256"])


def load(file=DEST):
    spec = audit.record(INDEX)
    ensure(
        spec["source"] == digest(bridge_data.INDEX)
        and spec["sha256"] == digest(file)
        and spec["voices"] == list(VOICES)
        and spec["script"] == digest(Path(__file__)),
        "Different training bank",
    )
    z = np.load(file, allow_pickle=False, mmap_mode="r")
    ensure(
        z.dtype == np.uint8 and list(z.shape) == spec["shape"] and z.shape[1:] == (2, 4, 64, 64),
        "Wrong training voices",
    )
    return z


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--folder", type=Path)
    p.add_argument("--output", type=Path, default=DEST)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    build(a.folder, a.output, a.workers, a.write)
