"""Evaluate all sealed command readouts on the same spoken and written requests."""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiberjepa import Predictor
from fiberjepa.modifier import Readout
from fiberjepa.steering import CHECKPOINT, concepts_input, modifier_tokens

from . import modifier_data as data
from . import modifier_fit as ref
from . import modifier_lock as original
from . import modifier_norm as study
from .modifier_fresh import VOICES, requests
from .robot_data import ensure


def render(text, voice, speed):
    if (voice, speed) not in VOICES or "\n" in text or len(text.encode()) > 96:
        raise ValueError("Invalid synthesis request")
    p = subprocess.run(
        ["espeak-ng", "-v", voice, "-s", str(speed), "--stdout", "--stdin"],
        input=(text + "\n").encode(),
        timeout=20,
        capture_output=True,
        check=True,
    )
    ensure(not p.stderr, "Unexpected synthesizer output")
    return data.signal(p.stdout)


def previous():
    return {
        h
        for split in ("train", "dev", "test", "balance")
        for h in json.loads((data.ROOT / split / "features.json").read_text())["waveforms"]
    }


@torch.inference_mode()
def prepare(batch=32):
    ensure(study.LOCK.is_file(), "Freeze all fits before testing")
    rows = requests()
    lines, labels = zip(*rows, strict=True)
    p = Predictor.from_checkpoint(data.WEIGHTS, sha256=CHECKPOINT)
    x, tokens, hashes, lengths = [], [], [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for setting in [None, *VOICES]:
            z, tok = [], []
            for start in range(0, len(lines), batch):
                chunk = list(lines[start : start + batch])
                if setting is None:
                    inputs = {"text": p.text(chunk)}
                else:
                    waves = list(pool.map(lambda line: render(line, *setting), chunk))
                    hashes.extend(data.data_sha(v.numpy()) for v in waves)
                    lens = [len(v) for v in waves]
                    lengths.extend(lens)
                    inputs = {
                        "audio": p.speech(
                            torch.nn.utils.rnn.pad_sequence(waves, batch_first=True),
                            torch.tensor(lens),
                        )
                    }
                z.append(concepts_input(p, inputs).cpu())
                tok.append(modifier_tokens(p, inputs).cpu())
            x.append(torch.cat(z))
            tokens.append(torch.cat(tok))
            print(setting, x[-1].shape, tokens[-1].shape, flush=True)
    ensure(
        len(set(hashes)) == 4 * len(lines) and set(hashes).isdisjoint(previous()),
        "Repeated waveform",
    )
    ensure(
        all(torch.isfinite(v).all() for v in x + tokens)
        and all(v.ne(0).any(-1).any(-1).all() for v in tokens),
        "Invalid features",
    )
    xt = torch.stack(x)
    y = torch.tensor(labels)
    z = dict(text=xt[0].numpy(), audio=xt[1:].numpy(), labels=y.numpy())
    out = study.ROOT / "fresh"
    out.mkdir(exist_ok=True, parents=True)
    meta = dict(
        split="fresh",
        phrases=rows,
        voices=VOICES,
        checkpoint=CHECKPOINT,
        batch=batch,
        torch=str(torch.__version__),
        engine=subprocess.check_output(["espeak-ng", "--version"], text=True)
        .split("Data at:")[0]
        .strip(),
        waveforms=hashes,
        samples=lengths,
        arrays={k: data.data_sha(v) for k, v in z.items()},
        tokens=[data.data_sha(t.numpy()) for t in tokens],
    )
    target = Path("scratch/modifier_tokens/fresh.npz")
    target.parent.mkdir(exist_ok=True, parents=True)
    np.savez(target, text=tokens[0].numpy(), audio=torch.stack(tokens[1:]).numpy())
    np.savez_compressed(out / "features.npz", **z)
    (out / "features.json").write_text(json.dumps(meta, indent=2) + "\n")
    tokens[0] = F.pad(tokens[0], (0, 0, 0, tokens[1].shape[1] - tokens[0].shape[1]))
    return xt, torch.stack(tokens), y


def run():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    weights = study.verify()["weights"]
    earlier = original.run()["weights"]
    for split in ("test", "fresh"):
        x, tok, y = ref.cached(split) if split == "test" else prepare()
        folder = study.ROOT / split
        folder.mkdir(exist_ok=True, parents=True)
        for mode in (*ref.ARMS, *study.MODES):
            new = mode in study.MODES
            features = x
            if new:
                with np.load(study.ROOT / (mode + ".npz"), allow_pickle=False) as f:
                    features = study.standardize(x, f)
            for seed in ref.SEEDS:
                name = f"{mode}_{seed}"
                src = name if new else ref.comparison(mode, seed)
                path = (study.WEIGHTS if new else ref.WEIGHTS) / (src + ".pt")
                head = Readout.restore(path, sha256=(weights if new else earlier)[src])
                logits, codes = study.predict(head, features, tok)
                if split == "test" and not new:
                    with np.load(data.ROOT / "test" / (src + ".npz"), allow_pickle=False) as old:
                        np.testing.assert_array_equal(codes, old["codes"])
                np.savez_compressed(folder / (name + ".npz"), logits=logits, codes=codes)
                print(split, name, (codes == y.numpy()).sum(1).tolist(), flush=True)


if __name__ == "__main__":
    run()
