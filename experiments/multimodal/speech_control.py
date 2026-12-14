"""Frozen transfer from recorded, isolated words to action selection in TwoRoom.

The policy receives camera measurements, current position, an utterance and
the same eight candidate programs in each paired world. It cannot access
the word identity, wall orientation, door coordinate or truth trajectories.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint

from . import speech_world, streams
from .download import digest
from .intent import WORDS
from .robot_data import ensure, store
from .train import setup

METHODS = (
    "voice",
    "typed",
    "without_camera",
    "other_camera",
    "without_voice",
    "opposite_voice",
    "mean_only",
    "decoded",
)


def clips(ds, labels, seed):
    """Balance speakers within each word and never reuse one utterance across groups."""
    rng = np.random.default_rng(seed)
    real = ds.classes[ds.data["label"].long()].cpu().numpy()
    people = ds.data["speaker"].cpu().numpy()
    selected = np.empty_like(labels)
    for number, word in enumerate(WORDS):
        indices = np.flatnonzero(real == ds.labels.index(word))
        order = []
        for person in rng.permutation(np.unique(people[indices])):
            rows = indices[people[indices] == person]
            order.append(rng.permutation(rows))
        balanced = [x[i] for i in range(max(map(len, order))) for x in order if i < len(x)]
        n = int((labels == number).sum())
        ensure(len(balanced) >= n, "Insufficient clips")
        selected[labels == number] = balanced[:n]
    ensure(len(np.unique(selected)) == selected.size, "Reused clip")
    return selected, people[selected]


def decide(model, scene, current, programs, cue, *, mean_only=False):
    """Choose the predicted endpoint making most progress along a learned intent."""
    intent = model.predict(scene, [("state", 8)], cue=cue, check=False).values[:, 0, :2] - current
    outcome = model.candidates(scene, [("state", 8)], programs, aggregate_only=mean_only)
    displacement = outcome.values[:, :, 0, :2] - current[:, None]
    score = (displacement * intent[:, None]).sum(-1)
    return score


def policy(model, picture, current, audio, programs, typed, words):
    """Batch convention [group, door alternative, utterance alternative, ...].

    The typed listener is a separate diagnostic given the correct text.
    The primary listener passes a continuous audio prediction to the same
    dynamics model, with no step that identifies or looks up the command.
    """
    sound = model.observe({"audio": Signal.now(audio)}, check=False)
    cue = model.predict(sound, [("text", 0)], check=False).latent[:, 0]
    top = (cue @ words.T).argmax(1)
    decoded = words.index_select(0, top)
    other = cue.view(-1, 2, 2, cue.size(-1)).flip(2).flatten(0, 2)
    rgb = Signal.now(picture)
    state = Signal.now(current)
    full = model.observe({"rgb": rgb, "state": state}, check=False)
    blind = model.observe({"state": state}, check=False)
    swapped = picture.view(-1, 2, 2, 64, 64, 3).flip(1).flatten(0, 2)
    opposite = model.observe({"rgb": Signal.now(swapped), "state": state}, check=False)
    scenes = (full, full, blind, opposite, full, full, full, full)
    goals = (cue, typed, cue, cue, None, other, cue, decoded)
    scores = {
        k: decide(model, scene, current, programs, goal, mean_only=k == "mean_only")
        for k, scene, goal in zip(METHODS, scenes, goals, strict=True)
    }
    return top, scores


def summary(data):
    cross = np.broadcast_to(data["cross"][:, None, :], data["voice"].shape)
    stats = {}
    for k in METHODS:
        mask = data[k].astype(bool)
        pair = mask[cross].reshape(-1, 2)
        stats[k] = dict(
            total=int(mask.sum()),
            opening=int(mask[~cross].sum()),
            crossing=int(pair.sum()),
            both=int(pair.all(1).sum()),
            all_four=int(mask.all((1, 2)).sum()),
        )
    return stats


@torch.inference_mode()
def evaluate(bundle, ds, world, split, batch):
    model = bundle.model
    norm = bundle.calibration["tworoom"]
    device = ds.device
    ids, people = clips(ds, world["label"], speech_world.SEEDS[split] + 38)
    labels = ds.data["label"][torch.as_tensor(ids, device=device)].long()
    words = model.target({"text": Signal.now(ds.tokens)})
    encoded = model.target({"text": Signal.now(encode_text(WORDS, device=device))})
    data = {"utterance": ids, "speaker": people, "label": world["label"], "cross": world["cross"]}
    results = []
    for i in range(0, len(ids), batch):
        sl = slice(i, i + batch)
        n = len(ids[sl])

        def tensor(name):
            return torch.as_tensor(world[name][sl], device=device)

        def across_doors(x):
            return x[:, None].expand(-1, 2, *x.shape[1:]).flatten(0, 2)

        programs = tensor("plan").repeat_interleave(4, 0)
        image = tensor("images").flatten(0, 1).repeat_interleave(2, 0)
        observation = norm.normalize("state", tensor("state")).repeat_interleave(4, 0)
        audio = across_doors(ds.data["audio"][torch.as_tensor(ids[sl], device=device)])
        written = across_doors(encoded[tensor("label").long()])
        top, scores = policy(model, image, observation, audio, programs, written, words)
        report = {"recognized": (top == across_doors(labels[sl])).view(n, 2, 2).cpu().numpy()}
        outcome = tensor("hit")
        for key, value in scores.items():
            score = value.view(n, 2, 2, -1)
            choice = score.argmax(-1)
            report[key] = outcome.gather(-1, choice[..., None]).squeeze(-1).cpu().numpy()
            report[key + "_choice"] = choice.cpu().numpy().astype(np.int8)
            report[key + "_scores"] = score.cpu().numpy()
        results.append(report)
    data.update({k: np.concatenate([r[k] for r in results]) for k in results[0]})
    ensure(np.array_equal(data["recognized"][:, 0], data["recognized"][:, 1]), "Audio dependence")
    ensure(
        np.array_equal(data["without_camera_choice"][:, 0], data["without_camera_choice"][:, 1]),
        "Hidden camera leaked",
    )
    ensure(
        np.array_equal(
            data["without_voice_choice"][:, :, 0], data["without_voice_choice"][:, :, 1]
        ),
        "Hidden instruction leaked",
    )
    return data


def run(a):
    setup(torch.device(a.device), 0)
    pack = load_checkpoint(a.model, device=a.device)
    speech = streams.load(
        "speech", a.split, device=a.device, root=a.root, stats={}, verify=not a.repacked
    )
    path = a.world / (a.split + ".npz")
    with np.load(path, allow_pickle=False) as source:
        world = {k: source[k] for k in ("images", "state", "label", "cross", "plan", "hit")}
    data = evaluate(pack, speech, world, a.split, a.batch)
    dest = a.output / a.model.stem / (a.split + ".npz")
    store(dest, **data)
    report = dict(
        model=digest(a.model),
        speech=speech.sha256,
        world=digest(path),
        file=digest(dest),
        split=a.split,
        groups=len(data["cross"]),
        decisions=data["voice"].size,
        clips=data["utterance"].size,
        speakers=len(np.unique(data["speaker"])),
        recognized=int(data["recognized"][:, 0].sum()),
        batch=a.batch,
        stats=summary(data),
    )
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["stats"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--split", choices=speech_world.SEEDS, default="dev")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--world", type=Path, default=speech_world.DEFAULT)
    p.add_argument("--output", type=Path, default=Path("results/multimodal/voice"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--repacked", action="store_true")
    run(p.parse_args())
