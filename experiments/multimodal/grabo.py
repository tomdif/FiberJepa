"""Read navigation intent from speech, with no update or with a shared paired context."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiber.multimodal import Signal, load_checkpoint
from fiber.multimodal.context import PairedContext
from fiber.multimodal.utterance import sentences

from . import audit, tables, train
from . import grabo_data as data
from .download import digest
from .robot_data import ensure, store

ROOT = audit.ROOT / "grabo"
OMIT = (1, 6, 9, 10, 14, 18, 21, 23)  # one-based recording directories
FAMILIES = {
    "audio": ("audio",),
    "predict": ("predict",),
    "acoustic": ("mel",),
    "both": ("mel", "predict"),
}
SPLITS = ("dev", "test", "english")


def prompt(label, language):
    """Generate a controlled template from the desired effect, without reading a transcript."""
    act, speed, *args = data.semantics(label)
    en = language == "english"
    throttle = {"fast": "quickly" if en else "snel", "slow": "slowly" if en else "langzaam"}[speed]
    if act == "turn_rel":
        heading = {
            "south": "around" if en else "om",
            "west": "left" if en else "naar links",
            "east": "right" if en else "naar rechts",
        }[args[0]]
        return f"turn {heading} {throttle}" if en else f"draai {throttle} {heading}"
    if act == "move_abs":
        place = {
            "centerx": "the center" if en else "het midden",
            "left": "the upper left" if en else "linksboven",
            "right": "the lower right" if en else "rechtsonder",
        }[args[0]]
        return f"move {throttle} to {place}" if en else f"rij {throttle} naar {place}"
    distance = {
        "little": "a short distance" if en else "een klein stukje",
        "normal": "a medium distance" if en else "een stukje",
        "alot": "a long distance" if en else "een lang stuk",
    }[args[0]]
    direction = {
        "forward": "forward" if en else "vooruit",
        "backward": "backward" if en else "achteruit",
    }[args[1]]
    return (
        f"move {direction} {throttle} for {distance}"
        if en
        else f"rij {throttle} {distance} {direction}"
    )


def vocabulary():
    """A binary attribute matrix. Include only one coordinate for the three absolute places."""

    def factors(y):
        action, speed, *rest = data.semantics(y)
        if action == "move_abs":
            rest = rest[:1]
        return (action, speed, *rest)

    parts = [factors(i) for i in range(data.LABELS)]
    names = sorted({v for seq in parts for v in seq})
    return torch.tensor([[float(v in seq) for v in names] for seq in parts])


def batches(split):
    """Masks depend only on the preassigned identities, repetitions and command groups."""
    ensure(split in SPLITS, "Unexpected split")
    s, label, r = torch.from_numpy(data.rows()).long().T
    support = torch.isin(s, torch.tensor([data.ORDER.index(i) for i in data.PEOPLE["support"]]))
    target = [data.ORDER.index(i) for i in data.PEOPLE[split]]
    q = torch.isin(s, torch.tensor(target))
    ensure(not (support & q).any(), "Support speaker among queries")
    held = torch.isin(label + 1, torch.tensor(OMIT))
    yield "direct", None, q
    yield "across", support, q
    yield "compose", support & ~held, q & held
    for k in (1, 4):
        for j in target:
            yield "same" + str(k), (s == j) & (r < k), (s == j) & (r >= k)


def fit(keys, y, support, query):
    ensure(not (support & query).any(), "Labeled utterance among queries")
    n = int(support.sum())
    fn = PairedContext.fit(
        [x[support] for x in keys],
        y[support],
        available=torch.arange(n),
        at=n,
        capacity=n,
        ridge=0.02,
    )
    return fn.predict([x[query] for x in keys], at=n)


def scores(values, split):
    _, y, _ = torch.from_numpy(data.rows()).long().T
    attributes = vocabulary()
    kinds = torch.eye(data.LABELS)
    results = {}

    def record(mode, q, score):
        ensure(
            score.size(0) == int(q.sum())
            and score.size(1) == data.LABELS
            and torch.isfinite(score).all(),
            "Bad scores",
        )
        best = score == score.amax(1, keepdim=True)
        # Tie credit is uniform. Store an aggregate confusion matrix per query speaker.
        frac = best.double() / best.sum(1, keepdim=True)
        out = (kinds[y[q]].double().T @ frac).numpy()
        results.setdefault(mode, []).append(out)

    for mode, s, q in batches(split):
        people = torch.from_numpy(data.rows()[:, 0].astype(np.int64))
        if s is None:
            for x in ("predict", "audio"):
                for language in ("english", "dutch"):
                    sim = values[x] @ values[language].T
                    for person in torch.unique(people[q]):
                        selection = q & (people == person)
                        record("_".join((mode, x, language)), selection, sim[selection])
            continue
        for family, keys in FAMILIES.items():
            features = [values[k] for k in keys]
            codes = attributes if mode == "compose" else torch.cat((attributes, kinds), 1)
            z = fit(features, codes[y], s, q)
            predicted = z[:, : attributes.size(1)]
            sim = 2 * predicted @ attributes.T - attributes.square().sum(1)
            logits = {"factors": sim}
            if mode != "compose":
                logits["closed"] = z[:, attributes.size(1) :]
            else:
                keep = torch.isin(torch.arange(1, data.LABELS + 1), torch.tensor(OMIT))
                logits["restricted"] = sim.masked_fill(~keep[None], -1e6)
            for v in torch.unique(people[q]):
                for field, h in logits.items():
                    record("_".join((mode, family, field)), q & (people == v), h[people[q] == v])
    return {k: np.stack(v) for k, v in results.items()}


@torch.inference_mode()
def encode(model, z, device, split):
    result = {}
    for language in ("english", "dutch"):
        labels = [prompt(i, language) for i in range(data.LABELS)]
        result[language] = model.target({"text": sentences(labels, device=device)}).cpu()
    latent = []
    forecast = []
    mel = []
    _, support, query = next(t for t in batches(split) if t[0] == "across")
    include = support | query
    for chunk in torch.from_numpy(z[include.numpy()]).split(128):
        obs = model.observe({"audio": Signal(chunk.to(device))})
        latent.append(model.encoder.embed(obs).cpu())
        forecast.append(model.predict(obs, [("text", 0)]).latent[:, 0].cpu())
        full = chunk.float().permute(0, 2, 1, 3).flatten(2)
        mel.append(F.avg_pool2d((full - 128) / 42.5, (2, 8)).flatten(1))
    for key, parts in (("audio", latent), ("predict", forecast), ("mel", mel)):
        codes = torch.cat(parts)
        result[key] = torch.zeros(len(z), codes.size(1), dtype=codes.dtype)
        result[key][include] = codes
    return result


def metadata(name, split, path):
    return dict(
        model=tables.identity(name),
        split=split,
        data=digest(data.INDEX),
        procedure=digest(Path(__file__)),
        context=digest(Path("fiber/multimodal/context.py")),
        ledger=digest(path),
    )


def run(a):
    device = torch.device(a.device)
    train.setup(device, 0)
    z = data.load(a.cache)
    for path in a.models:
        model = load_checkpoint(path, device=device, sha256=tables.identity(path.stem)).model
        for split in a.split:
            features = encode(model, z, device, split)
            dest = ROOT / path.stem / (split + ".npz")
            summary = dest.with_suffix(".json")
            d = scores(features, split)
            store(dest, **d)
            meta = metadata(path.stem, split, dest)
            if summary.exists():
                ensure(audit.record(summary) == meta, "Different results")
            else:
                with summary.open("x") as f:
                    f.write(json.dumps(meta, indent=2) + "\n")
            show = (
                "direct_predict_english",
                "across_acoustic_closed",
                "across_predict_closed",
                "across_both_closed",
                "compose_predict_factors",
                "same1_predict_closed",
            )
            print(
                path.stem,
                split,
                {k: round(float(np.trace(d[k].sum(0)) / d[k].sum()), 5) for k in show},
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cache", type=Path, default=data.CACHE)
    p.add_argument("--split", choices=SPLITS, nargs="+", default=["dev"])
    run(p.parse_args())
