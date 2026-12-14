"""Cross a photo pair with a fixed pair of possible spoken or written descriptions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiber.multimodal import Signal, load_checkpoint
from fiberjepa import association

from . import audit, flickr_data, spoken, spoken_data, spoken_eval, spoken_keys, tables, train
from .download import digest
from .robot_data import ensure, store

SEED = 621509
BATCH = 128
TRIALS = 5
SELECT = ("forward", "reverse", "direct", "reciprocal")
METHODS = ("image", "options", "add", "concat", *SELECT, "given", "wrong")
TARGETS = ("text", "audio")
PARTS = ("dev", "flickr")
DEST = audit.ROOT / "association"


def layout(owner, phrase):
    """One question per selected caption. Paired queries differ in the photo only."""
    rng = np.random.default_rng(SEED)
    owners = np.asarray(owner)
    ensure(owners.shape == phrase.shape and np.all(np.diff(owners) >= 0), "Unsorted source")
    _, starts, counts = np.unique(owners, return_index=True, return_counts=True)
    pool = []
    for i, n in zip(starts, counts, strict=True):
        _, unique = np.unique(phrase[i : i + n], return_index=True)
        if len(unique) >= TRIALS:
            pool.append(rng.permutation(i + np.sort(unique))[:TRIALS])
    ensure(len(pool) >= 2, "Too few distinct candidate sets")
    remaining = rng.permutation(np.array(pool))
    remaining = remaining[: len(remaining) // 2 * 2]
    for _ in range(1000):
        both = remaining.reshape(-1, 2, TRIALS)
        keys = phrase[both]
        if not np.any(keys[:, 0, :, None] == keys[:, 1, None, :]):
            return both.transpose(0, 2, 1).copy()
        remaining = rng.permutation(remaining)
    raise ValueError("Cannot prevent shared sentences between alternatives")


def concatenate(a, b):
    """Join whole descriptions. Right-align so padding never creates a time interval."""
    ensure(a.channels is b.channels is a.times is b.times is None, "Expected caption signals")
    values = torch.cat([a.values, b.values], 1)
    if a.present is None and b.present is None:
        return Signal(values)
    both = torch.cat([a.present, b.present], 1)
    order = both.long().argsort(dim=1, stable=True)
    batch = torch.arange(len(both), device=order.device)[:, None]
    return Signal(values[batch, order], both[batch, order])


def chunks(rows, batch=BATCH):
    for j in range(0, len(rows), batch):
        yield rows[j : j + batch]


def codes(net, ds, device):
    keys = {}
    query = {}
    rows = np.arange(len(ds.owner))
    for k in spoken.MODALITIES:
        if k == "audio":
            first, inverse = rows, rows
        else:
            first, inverse = spoken_eval.first_index(ds.owner if k == "rgb" else ds.phrase)
        others = tuple(t for t in spoken.MODALITIES if t != k)
        blocks = []
        for now in chunks(first):
            mem = net.observe({k: ds.signal(k, now, device)})
            target = net.encoder.embed(mem)
            other = net.predict(mem, [(t, 0) for t in others]).latent
            blocks.append(torch.cat([target[:, None], other], dim=1))
        values = torch.cat(blocks, 0)[torch.as_tensor(inverse, device=device)]
        keys[k] = values[:, 0]
        for t, p in zip(others, values[:, 1:].unbind(1), strict=True):
            query[k, t] = p
    return keys, query


def predict_joint(net, ds, device, images, options, k, t):
    """Run both photo and option queries, always in shared candidate order."""
    separate = []
    joined = []
    for row in chunks(np.arange(len(images))):
        view = ds.signal("rgb", images[row], device)
        left, right = (ds.signal(k, idx, device) for idx in options[row].T)

        def ask(s):
            return net({"rgb": view, k: s}, [(t, 0)]).latent[:, 0]

        separate.append(torch.stack((ask(left), ask(right)), dim=1))
        joined.append(0.5 * (ask(concatenate(left, right)) + ask(concatenate(right, left))))
    return torch.cat(separate), torch.cat(joined)


def decision(scores):
    best = scores == scores.amax(1, keepdim=True)
    return best.float() / best.sum(1, keepdim=True)


def ranks(keys, query, rows, labels, pair, joined, k, t):
    """Score exactly the same two alternatives for each direction before labeling."""
    device = labels.device
    idx = torch.as_tensor(rows, device=device)
    choice = idx.repeat_interleave(2, dim=0)
    images = idx.flatten()
    sims = association.compare(
        keys["rgb"][images], query["rgb", k][images], keys[k][choice], query[k, "rgb"][choice]
    )
    target = F.normalize(keys[t], dim=-1).T
    scores = {}

    def compare(name, z):
        scores[name] = F.normalize(z, dim=-1) @ target

    compare("image", query["rgb", t][images])
    # Score an option pair once and reuse its result, independently of the picture query.
    option_scores = (F.normalize(query[k, t][idx], dim=-1) @ target).amax(1)
    scores["options"] = option_scores.repeat_interleave(2, dim=0)
    scores["add"] = 0.5 * (scores["image"] + scores["options"])
    compare("concat", joined)
    for name in SELECT:
        weights = decision(getattr(sims, name))
        compare(name, (weights[:, :, None] * pair).sum(1))
    # Only these diagnostics and the rank calculation access correspondence.
    side = torch.arange(len(images), device=device) % 2
    position = torch.arange(len(images), device=device)
    compare("given", pair[position, side])
    compare("wrong", pair[position, 1 - side])
    answer = labels[images, None] == labels[None]
    return torch.stack([spoken_eval.rank(scores[s], answer) for s in METHODS], 1), torch.stack(
        sims, 1
    )


@torch.inference_mode()
def evaluate(net, ds, device):
    rows = layout(ds.owner, ds.phrase)
    out = dict(owner=ds.owner, phrase=ds.phrase, shared=ds.shared, rows=rows)
    keys, query = codes(net, ds, device)
    labels = torch.as_tensor(ds.phrase, device=device)
    for k, t in (("audio", "text"), ("text", "audio")):
        receipts = []
        sims = []
        for group in chunks(rows.reshape(-1, 2), BATCH // 2):
            images = group.ravel()
            options = np.repeat(group, 2, axis=0)
            pair, joined = predict_joint(net, ds, device, images, options, k, t)
            result, measure = ranks(keys, query, group, labels, pair, joined, k, t)
            receipts.append(result.cpu())
            sims.append(measure.cpu())
        out[t] = torch.cat(receipts).numpy()
        out[t + "_scores"] = torch.cat(sims).numpy()
    return out


def spec(part):
    inputs = spoken_data.INDEX if part == "dev" else flickr_data.INDEX
    return dict(
        inputs=digest(inputs),
        protocol=digest(Path(__file__)),
        pairing=digest(Path(association.__file__)),
        seed=SEED,
        trials=TRIALS,
        batch=BATCH,
        methods=list(METHODS),
        targets=list(TARGETS),
        part=part,
    )


def check_groups(d, part):
    expected = (
        audit.record(spoken_keys.INDEX)["parts"]["dev"]
        if part == "dev"
        else audit.record(flickr_data.INDEX)["keys"]
    )
    ensure(expected == spoken_keys.identity(d), "Incorrect inputs")
    ensure(np.array_equal(layout(d["owner"], d["phrase"]), d["rows"]), "Incorrect matching")


def run(a):
    device = torch.device(a.device)
    train.setup(device, SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ds = spoken.load("dev") if a.part == "dev" else flickr_data.load(flickr_data.ROOT)[0]
    for model in a.models:
        sha = digest(model)
        if a.part != "dev":
            ensure(sha == tables.identity(model.stem), "Unregistered holdout model")
        pack = load_checkpoint(model, device=device, sha256=sha)
        result = evaluate(pack.model, ds, device)
        check_groups(result, a.part)
        path = a.out / a.part / (model.stem + ".npz")
        store(path, **result)
        stamp = path.with_suffix(".json")
        tables.setfile(
            stamp, dict(model=sha, sha256=digest(path), **spec(a.part)), not stamp.exists()
        )
        for t in TARGETS:
            print(
                model.stem,
                t,
                len(result[t]),
                {
                    m: round(float(spoken_eval.hits(result[t][:, i])[:, 0].mean() * 100), 3)
                    for i, m in enumerate(METHODS)
                },
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--part", choices=PARTS, default="dev")
    p.add_argument("--out", type=Path, default=DEST)
    run(p.parse_args())
