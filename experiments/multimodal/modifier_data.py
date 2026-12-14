"""Cache modifier features without storing audio. The readout never sees file names."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from fiberjepa import Predictor
from fiberjepa.steering import CHECKPOINT, concepts_input, modifier_tokens

from .modifier_balance import extras
from .modifier_phrases import RENDERINGS, phrases
from .narration_data import signal

ROOT = Path("results/multimodal/modifiers")
WEIGHTS = Path("models/multimodal/shared12_s0.pt")
LOCK = Path("benchmarks/multimodal/frozen/modifiers.json")


def rows_for(split):
    return extras() if split == "balance" else phrases()[split]


def voices_for(split):
    return RENDERINGS["train" if split == "balance" else split]


def render(text, voice, speed):
    if (voice, speed) not in sum(RENDERINGS.values(), ()) or "\n" in text or len(text) > 128:
        raise ValueError("Unknown voice or invalid request")
    p = subprocess.run(
        ["espeak-ng", "-v", voice, "-s", str(speed), "--stdout", "--stdin"],
        input=(text + "\n").encode(),
        timeout=20,
        capture_output=True,
        check=True,
    )
    if p.stderr:
        raise ValueError("Unexpected synthesizer warning")
    return signal(p.stdout)


def data_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def prepare(p, split, batch):
    out = ROOT / split
    if split == "test" and not LOCK.is_file():
        raise ValueError("Freeze the readout before testing")
    out.mkdir(exist_ok=True, parents=True)
    rows = rows_for(split)
    lines = [s for s, _ in rows]
    text = []
    token_folder = Path("scratch/modifier_tokens")
    token_folder.mkdir(parents=True, exist_ok=True)
    written = []
    for j in range(0, len(rows), batch):
        text.append(concepts_input(p, {"text": p.text(lines[j : j + batch])}).cpu().numpy())
        written.append(modifier_tokens(p, {"text": p.text(lines[j : j + batch])}).cpu().numpy())
    text = np.concatenate(text)
    tokens = [np.concatenate(written)]
    recordings = []
    hashes = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for voice, speed in voices_for(split):
            audio = []
            spoken = []
            for j in range(0, len(rows), batch):
                waves = list(pool.map(lambda s: render(s, voice, speed), lines[j : j + batch]))
                hashes.extend([data_sha(x.numpy()) for x in waves])
                clips = p.speech(
                    torch.nn.utils.rnn.pad_sequence(waves, batch_first=True),
                    torch.tensor([len(x) for x in waves]),
                )
                audio.append(concepts_input(p, {"audio": clips}).cpu().numpy())
                spoken.append(modifier_tokens(p, {"audio": clips}).cpu().numpy())
            tokens.append(np.concatenate(spoken))
            recordings.append(np.concatenate(audio))
            print(split, voice, len(audio), flush=True)
    data = dict(text=text, audio=np.stack(recordings), labels=np.asarray([i for _, i in rows]))
    if len(set(hashes)) != len(hashes) or not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Duplicate audio or invalid features")
    meta = dict(
        split=split,
        checkpoint=CHECKPOINT,
        phrases=rows,
        voices=voices_for(split),
        batch=batch,
        torch=str(torch.__version__),
        engine=subprocess.check_output(["espeak-ng", "--version"], text=True)
        .split("Data at:")[0]
        .strip(),
        waveforms=hashes,
        arrays={k: data_sha(x) for k, x in data.items()},
    )
    meta["tokens"] = [data_sha(t) for t in tokens]
    np.savez(token_folder / (split + ".npz"), text=tokens[0], audio=np.stack(tokens[1:]))
    np.savez_compressed(out / "features.npz", **data)
    (out / "features.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", choices=(*RENDERINGS, "balance"), nargs="+")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(3)
    p = Predictor.from_checkpoint(WEIGHTS, sha256=CHECKPOINT)
    for split in args.splits:
        prepare(p, split, args.batch)
