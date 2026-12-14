"""Re-encode commands with the very same checkpoint used for arm predictions."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from fiber.multimodal.inference import Bundle
from fiberjepa import Predictor
from fiberjepa.steering import concepts_input, modifier_tokens

from ..packing import kinetic, press
from ..packing import protocol as proto
from . import modifier_data as old
from . import modifier_fresh
from . import tempo_capture as capture
from .modifier_balance import normalize

TEACH = capture.SEEN + (6,)
SPLITS = ("teach", "check", "paired", "previous")
ROOT = capture.ROOT / "words"
TOKENS = capture.ROOT / "tokens"
BATCH = 32


def words(split):
    if split == "teach":
        subset = (*old.rows_for("train"), *old.rows_for("balance"))
        rows = tuple((t, k) for t, k in subset if k in TEACH)
        voices = old.voices_for("train")
    elif split == "check":
        subset = (*old.rows_for("dev"), *modifier_fresh.requests())
        rows = tuple((t, k) for t, k in subset if k in TEACH)
        voices = modifier_fresh.VOICES
    elif split == "previous":
        rows = old.rows_for("test")
        voices = old.voices_for("test")
    elif split == "paired":
        from . import tempo_phrases

        rows = tempo_phrases.pairs()
        voices = tempo_phrases.VOICES
    else:
        raise ValueError("Unknown partition")
    texts = [normalize(t) for t, _ in rows]
    proto.check(
        len(texts) == len(set(texts)) and len(voices) == len({v for v, _ in voices}),
        "Duplicate words or voices",
    )
    if split != "teach":
        prompts, speakers = words("teach")
        proto.check(
            not set(texts).intersection(normalize(t) for t, _ in prompts), "Repeated training input"
        )
        proto.check(
            not {v for v, _ in voices}.intersection(v for v, _ in speakers), "Repeated voice"
        )
    return tuple(rows), tuple(voices)


def speak(text, voice, speed):
    r = subprocess.run(
        ["espeak-ng", "-v", voice, "-s", str(speed), "--stdout", "--stdin"],
        input=(text + "\n").encode(),
        timeout=20,
        capture_output=True,
        check=True,
    )
    proto.check(not r.stderr, "Unrecognized voice")
    return old.signal(r.stdout)


def digest_tree(x):
    return {k: old.data_sha(v) for k, v in x.items()}


@torch.inference_mode()
def prepare(split):
    rows, voices = words(split)
    if split in ("paired", "previous"):
        from . import tempo_lock

        tempo_lock.verify()
    eng = (
        subprocess.check_output(["espeak-ng", "--version"], text=True).split("Data at:")[0].strip()
    )
    proto.check("1.52.0" in eng, "Wrong voice engine")
    system = press.system()
    p = Predictor(Bundle(system.world, system.calibration, {"sha256": kinetic.SHA}))
    lines = [s for s, _ in rows]
    proto.check(all(0 < len(t.encode()) <= 96 and "\n" not in t for t in lines), "Long sentence")
    keys, local, hashes = [], [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for v in (None, *voices):
            features, tokens = [], []
            for j in range(0, len(lines), BATCH):
                part = lines[j : j + BATCH]
                if v is None:
                    x = {"text": p.text(part)}
                else:
                    wav = list(pool.map(lambda s: speak(s, *v), part))
                    hashes.extend(old.data_sha(w.numpy()) for w in wav)
                    x = {
                        "audio": p.speech(
                            torch.nn.utils.rnn.pad_sequence(wav, batch_first=True),
                            torch.tensor([len(w) for w in wav]),
                        )
                    }
                features.append(concepts_input(p, x).numpy())
                tokens.append(modifier_tokens(p, x).half().numpy())
            keys.append(np.concatenate(features))
            local.append(np.concatenate(tokens))
            print(split, v, len(features), flush=True)
    proto.check(len(set(hashes)) == len(hashes), "Duplicated waveform")
    data = dict(keys=np.stack(keys), labels=np.array([k for _, k in rows]))
    patches = dict(words=local[0], voices=np.stack(local[1:]))
    proto.check(
        all(np.isfinite(x).all() for x in (*data.values(), *patches.values())),
        "Invalid representation",
    )
    meta = dict(
        split=split,
        phrases=rows,
        voices=voices,
        torch=str(torch.__version__),
        engine=eng,
        model=kinetic.SHA,
        batch=BATCH,
        waveforms=hashes,
        arrays=digest_tree(data),
        local=digest_tree(patches),
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    TOKENS.mkdir(exist_ok=True, parents=True)
    files = [ROOT / f"{split}.json", ROOT / f"{split}.npz", TOKENS / f"{split}.npz"]
    if files[0].exists():
        proto.check(
            json.loads(files[0].read_text()) == json.loads(json.dumps(meta)),
            "Regenerated inputs differ",
        )
    else:
        files[0].write_text(json.dumps(meta, indent=2) + "\n")
    for path, packet in zip(files[1:], (data, patches), strict=True):
        if not path.exists():
            np.savez_compressed(path, **packet)
        with np.load(path, allow_pickle=False) as f:
            proto.check(digest_tree(dict(f)) == digest_tree(packet), "Mismatched content")


def read(split, *, local=True):
    meta = json.loads((ROOT / f"{split}.json").read_text())
    prompts, voices = words(split)
    proto.check(
        meta["phrases"] == list(map(list, prompts))
        and meta["voices"] == list(map(list, voices))
        and meta["model"] == kinetic.SHA,
        "Mismatched teaching examples",
    )
    with np.load(ROOT / f"{split}.npz", allow_pickle=False) as f:
        data = dict(f)
    proto.check(digest_tree(data) == meta["arrays"], "Changed feature cache")
    np.testing.assert_array_equal(data["labels"], [k for _, k in prompts])
    if not local:
        return data
    with np.load(TOKENS / f"{split}.npz", allow_pickle=False) as f:
        patch = dict(f)
    proto.check(digest_tree(patch) == meta["local"], "Changed local features")
    t = np.pad(patch["words"], ((0, 0), (0, 40), (0, 0)))
    u = np.concatenate((t[None], patch["voices"]))
    proto.check(u.shape == (len(voices) + 1, len(prompts), 64, 192), "Token layout")
    return {k: torch.from_numpy(v) for k, v in dict(data, tokens=u).items()}


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("splits", nargs="+", choices=SPLITS)
    a = q.parse_args()
    for s in a.splits:
        prepare(s)
