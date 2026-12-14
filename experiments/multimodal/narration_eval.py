"""Read a robot command as speech or text and predict its effects using the same weights."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, load_checkpoint

from . import (
    audit,
    bridge,
    bridge_data,
    bridge_eval,
    bridge_overlap,
    droid_intent,
    droid_words,
    narration_data,
    spoken,
    spoken_eval,
    streams,
    tables,
    train,
)
from .download import digest
from .robot_data import ensure, store

ROOT = audit.ROOT / "narration"
BATCH = bridge_eval.BATCH
TRACKS = ("spoken", "via_text", "to_text", "spoken_scene", "text", "text_scene")
CUES = (
    "passive",
    "writing",
    "wrong_writing",
    "audio",
    "wrong_audio",
    "translation",
    "wrong_translation",
)


def overlap(corpus, part, text):
    ref = audit.record(bridge_overlap.INDEX)[corpus + "_" + part]
    path = bridge_data.ROOT / "train/clips.npz"
    ensure(
        digest(path) == audit.record(bridge_data.INDEX)["train"]["files"]["clips.npz"],
        "Changed training data",
    )
    with np.load(path, allow_pickle=False) as f:
        known = set(bridge_overlap.strings(f["text"]))
    words = bridge_overlap.strings(text)
    flags = bridge_overlap.flags(words, known)
    vocab = {w for t in known for w in t.split()}
    common = np.array([all(w in vocab for w in s.split()) for s in words], bool)
    ensure(ref["in_prior"] == 0, "Earlier label overlap")
    fingerprint = np.stack([np.zeros_like(flags), flags, common]).tobytes()
    ensure(hashlib.sha256(fingerprint).hexdigest() == ref["flags"], "Different labeled gallery")
    return flags, common


def corpus_data(bundle, corpus, part):
    if corpus == "bridge":
        ds = bridge.load(part)
        ensure(
            bundle.calibration.get("bridge", ds.calibration) == ds.calibration, "Mismatched robot"
        )
        obs = ds.observe
        d = ds.clips
        links = np.arange(len(d["text"]))[None] == d["label"][:, None]
        group = d["session"]
        alt = bridge_eval.indices(group, d["label"])[0]
    else:
        d = droid_words.load(part)
        ds = streams.load("droid", part, device="cpu", stats=bundle.calibration["droid"].stats)
        clips = droid_intent.observations(ds, d)

        def obs(rows, device):
            return droid_intent.context({k: v[rows].to(device) for k, v in clips.items()}, "full")

        group = d["scene"]
        links = d["links"]
        alt = None
    known, common = overlap(corpus, part, d["text"])
    evidence = dict(links=links, group=group, episode=d["episode"], known=known, common=common)
    if alt is not None:
        evidence["alternative"] = alt
        ensure(np.array_equal(known[d["label"]], d["familiar"]), "Unmatched sentence membership")
    return d["text"], obs, evidence


def sentence_bank(model, tokens, z, device):
    written = []
    for start in range(0, len(tokens), BATCH):
        x = torch.as_tensor(tokens[start : start + BATCH], device=device, dtype=torch.long)
        x = x[:, (x != 0).any((0, 2))]
        written.append(bridge_eval.encode(model, {"text": Signal(x, (x != 0).any(-1))}, "rgb"))
    key, image = (torch.cat(parts) for parts in zip(*written, strict=True))
    speech = []
    for voice in z:
        # One acoustic input has one embedding even if two distinct spellings coincide.
        ids, where = spoken_eval.first_index(spoken.labels(voice))
        chunks = []
        for x in torch.from_numpy(voice[ids]).split(BATCH):
            memory = model.observe({"audio": Signal(x.to(device))})
            forecast = model.predict(memory, [("text", 0), ("rgb", 0)]).latent
            chunks.append(torch.cat([model.encoder.embed(memory)[:, None], forecast], 1))
        speech.append(torch.cat(chunks)[torch.as_tensor(where, device=device)].unbind(1))
    return (key, image), speech


def predict_end(model, inputs, rows, evidence, words, speech):
    """Only cameras and arm histories up to the origin enter memory. No probe sees a control."""
    memory = model.observe(bridge.prefix(inputs))
    links = evidence["links"]
    ensure((links.sum(1) == 1).all(), "One command per replay")
    label = links.argmax(1)
    ref = label[rows]
    alt = label[evidence["alternative"][rows]]
    ensure((ref != alt).all(), "Matched foil")
    target = inputs["state"].values[:, -1]
    requested = [("state", bridge.HORIZON), ("rgb", bridge.HORIZON)]

    def error(goal):
        pred = model.predict(memory, requested, cue=goal).values[:, 0, : target.size(-1)]
        return (pred - target).abs()

    def pair(bank):
        return error(bank[ref]), error(bank[alt])

    passive = error(None)
    correct, wrong = pair(words[0])
    all_errors = []
    for audio, via, _ in speech:
        all_errors.append(torch.stack([passive, correct, wrong, *pair(audio), *pair(via)], 1))
    return torch.stack(all_errors, 1)


def ranks(scene, words, speech, links):
    valid = links.any(1)
    truth = links[valid]
    full, word, motion = scene
    text, img = words

    def sort(x, y, mask):
        scores = x @ y.T
        ensure(torch.isfinite(scores).all() and mask.any(1).all(), "Missing retrieval target")
        return spoken_eval.rank(scores, mask)

    outputs = []
    for audio, via, rgb in speech:
        outputs.append(
            dict(
                spoken=sort(full[valid], audio, truth),
                via_text=sort(word[valid], via, truth),
                to_text=sort(via, text, torch.eye(len(text), dtype=torch.bool, device=text.device)),
                spoken_scene=sort(rgb, motion, links.T),
                text=sort(word[valid], text, truth),
                text_scene=sort(img, motion, links.T),
            )
        )
    return {"rank_" + k: torch.stack([t[k] for t in outputs], 1).cpu().numpy() for k in TRACKS}


@torch.inference_mode()
def evaluate(bundle, corpus, part, device):
    model = bundle.model
    text, obs, evidence = corpus_data(bundle, corpus, part)
    z = narration_data.load(corpus, part)
    words, speech = sentence_bank(model, text, z, device)
    n = len(evidence["episode"])
    scenes = []
    errors = []
    for j in range(0, n, BATCH):
        rows = np.arange(j, min(j + BATCH, n))
        inputs = obs(rows, device)
        m = model.observe(inputs)
        sound, written = model.predict(m, [("audio", 0), ("text", 0)]).latent.unbind(1)
        primary = model.target({"rgb": inputs["rgb"]})
        scenes.append((sound, written, primary))
        if corpus == "bridge":
            errors.append(predict_end(model, inputs, rows, evidence, words, speech).cpu().numpy())
    if errors:
        evidence["errors"] = np.concatenate(errors)
    scene = tuple(torch.cat(v) for v in zip(*scenes, strict=True))
    links = torch.as_tensor(evidence["links"], device=device, dtype=torch.bool)
    return {**evidence, **ranks(scene, words, speech, links)}


def receipt(name, corpus, part, path):
    return dict(
        model=tables.identity(name),
        corpus=corpus,
        part=part,
        voices=list(narration_data.SPEAKERS),
        source=digest(narration_data.INDEX),
        overlap=digest(bridge_overlap.INDEX),
        evaluator=digest(Path(__file__)),
        batch=BATCH,
        tracks=list(TRACKS),
        cues=list(CUES) if corpus == "bridge" else [],
        related={
            k.__name__: digest(Path(k.__file__))
            for k in (spoken_eval, bridge, bridge_eval, bridge_overlap, droid_intent)
        },
        sha256=digest(path),
    )


def run(a):
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for p in a.models:
        ensure(
            a.split == "dev" or (p.stem != "partial4096" and not p.stem.startswith("ground_")),
            "No pilot on test",
        )
        model = load_checkpoint(p, device=device, sha256=tables.identity(p.stem))
        for corpus in a.corpora:
            d = evaluate(model, corpus, a.split, device)
            path = ROOT / p.stem / corpus / (a.split + ".npz")
            store(path, **d)
            extra = path.with_suffix(".json")
            note = receipt(p.stem, corpus, a.split, path)
            if not extra.exists():
                with extra.open("x") as f:
                    f.write(json.dumps(note, indent=2) + "\n")
            ensure(audit.record(extra) == note, "Different forecast ledger")
            print(
                p.stem,
                corpus,
                a.split,
                {
                    k: round(float(spoken_eval.hits(d["rank_" + k].reshape(-1, 3))[:, 0].mean()), 5)
                    for k in TRACKS
                },
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--split", choices=narration_data.PARTS, default="dev")
    p.add_argument(
        "--corpora",
        nargs="+",
        choices=tuple(narration_data.CORPORA),
        default=list(narration_data.CORPORA),
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())
