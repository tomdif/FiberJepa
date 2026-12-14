"""Full-gallery multimodal retrieval. No text, speech, features or photos in the results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint

from . import audit, spoken, spoken_data, spoken_objective, train
from .download import digest
from .robot_data import ensure, store

TARGETS = spoken.MODALITIES
K = (1, 5, 10)
SEED = 77508935
PARTS = ("dev", "val")


def replacement(owner, phrase):
    """The auxiliary recording always comes from a distinct picture and sentence."""
    rng = np.random.default_rng(SEED)
    rows = np.arange(len(owner))
    for _ in range(2048):
        alt = rng.permutation(rows)
        if np.all((owner != owner[alt]) & (phrase != phrase[alt])):
            return alt
    # Check rotations as a deterministic fallback for uneven group sizes.
    for i in rng.permutation(len(rows)):
        alt = np.roll(rows, int(i))
        if np.all((owner != owner[alt]) & (phrase != phrase[alt])):
            return alt
    raise ValueError("Cannot construct matched swaps")


def rank(scores, answer):
    """Count competitors, ties and valid ties at the best correct score."""
    best = scores.masked_fill(~answer, -torch.inf).amax(1, keepdim=True)
    tie = scores == best
    return torch.stack([(scores > best).sum(1), tie.sum(1), (tie & answer).sum(1)], 1).int()


def gallery(x, y, q, g, block):
    ensure(
        x.ndim == y.ndim == 2
        and x.shape[1] == y.shape[1]
        and len(q) == len(x)
        and len(g) == len(y),
        "Retrieval shapes",
    )
    ensure(block > 0 and torch.isfinite(x).all() and torch.isfinite(y).all(), "Invalid retrieval")
    q = torch.as_tensor(q, device=x.device)
    g = torch.as_tensor(g, device=x.device)
    result = torch.cat(
        [
            rank(z @ y.T, r[:, None] == g[None])
            for z, r in zip(x.split(block), q.split(block), strict=True)
        ]
    )
    ensure((result[:, 2] > 0).all(), "No correct gallery item")
    return result.cpu().numpy()


def hits(order):
    """Expected top-k credit for uniform ordering within an exact tie."""
    above, ties, good = order.T.astype(np.int64)
    ensure((above >= 0).all() and (ties >= good).all() and (good > 0).all(), "Invalid tied ranks")
    miss = np.ones(len(order))
    scores = []
    for j in range(max(K)):
        remaining = ties - j
        miss *= np.maximum(remaining - good, 0) / np.maximum(remaining, 1)
        scores.append(1 - miss.copy())
    table = np.column_stack([np.zeros(len(order)), *scores])
    slots = np.maximum(np.array(K)[None, :] - above[:, None], 0)
    return np.take_along_axis(table, slots, axis=1)


def first_index(label):
    _, first, inverse = np.unique(label, return_index=True, return_inverse=True)
    return first, inverse


def tasks():
    for y in TARGETS:
        for x in spoken_objective.goals(y, False):
            for method in ("direct", "predict"):
                yield f"{method}_{x}_to_{y}", x, y
        for tag in ("both", *["wrong_" + x for x in TARGETS if x != y]):
            yield f"{tag}_to_{y}", "joint", y


@torch.inference_mode()
def vectors(model, ds, devices, batch, alternate):
    rows = np.arange(len(ds.owner))
    # Duplicate candidates must remain ties, down to the last bit.
    mapping = {"rgb": first_index(ds.owner), "text": first_index(ds.phrase), "audio": (rows, rows)}
    keys = {}
    values = {}
    for k in TARGETS:
        first, where = mapping[k]
        other = spoken_objective.goals(k, False)
        chunks = []
        for i in range(0, len(first), batch):
            s = ds.signal(k, first[i : i + batch], devices)
            memory = model.observe({k: s}, check=True)
            code = model.encoder.embed(memory)
            pred = model.predict(memory, [(t, 0) for t in other]).latent
            chunks.append(torch.cat((code[:, None], pred), 1))
        code = torch.cat(chunks, 0).index_select(
            0, torch.tensor(where, dtype=torch.long, device=devices)
        )
        keys[k] = code[:, 0]
        for j, y in enumerate(other, 1):
            values["predict_" + k + "_to_" + y] = code[:, j]
            values["direct_" + k + "_to_" + y] = keys[k]
    for y in TARGETS:
        other = spoken_objective.goals(y, False)
        for wrong in (None, *other):
            chunks = []
            for i in range(0, len(rows), batch):
                sub = rows[i : i + batch]
                visible = {
                    s: ds.signal(s, alternate[sub] if s == wrong else sub, devices) for s in other
                }
                chunks.append(spoken_objective.joint(model, visible, y))
            tag = "both" if wrong is None else "wrong_" + wrong
            values[tag + "_to_" + y] = torch.cat(chunks)
    ensure(set(values) == {k for k, _, _ in tasks()}, "Missing retrieval")
    return keys, values


def labels(data, x, y):
    """Photo queries have one row per image. Mixed queries have one row per recording."""
    owner, phrase = data["owner"], data["phrase"]
    first = first_index(owner)[0]
    all_rows = np.arange(len(owner))
    origin = first if x == "rgb" else all_rows
    target = first if y == "rgb" else all_rows
    correct = owner if "rgb" in (x, y) else phrase
    return origin, target, correct


def measure(keys, values, data, block):
    for name, x, y in tasks():
        a, b, ids = labels(data, x, y)
        query = values[name].index_select(0, torch.as_tensor(a, device=keys[y].device))
        target = keys[y].index_select(0, torch.as_tensor(b, device=keys[y].device))
        data[name] = gallery(query, target, ids[a], ids[b], block)


def report(d):
    ensure(
        d.keys() == {"owner", "phrase", "shared", "alternate"} | {n for n, _, _ in tasks()},
        "Unknown gallery results",
    )
    ensure(np.array_equal(replacement(d["owner"], d["phrase"]), d["alternate"]), "Bad swap")
    out = {}
    for name, x, y in tasks():
        ids, targets, _ = labels(d, x, y)
        order = d[name]
        ensure(
            order.shape == (len(ids), 3) and (order[:, :2].sum(1) <= len(targets)).all(),
            "Rank counts",
        )
        h = hits(order)
        record = dict(
            queries=len(ids),
            gallery=len(targets),
            recall=h.mean(0).tolist(),
            tied=int((order[:, 1] > 1).sum()),
        )
        if x != "rgb":
            novel = ~d["shared"][ids]
            ensure(novel.any(), "No novel transcripts")
            record.update(new_queries=int(novel.sum()), new_recall=h[novel].mean(0).tolist())
        out[name] = record
    return out


def evaluate(model, ds, device, batch, block):
    alt = replacement(ds.owner, ds.phrase)
    d = dict(owner=ds.owner, phrase=ds.phrase, shared=ds.shared, alternate=alt)
    with torch.inference_mode():
        keys, values = vectors(model, ds, device, batch, alt)
        measure(keys, values, d, block)
    return d


def run(a):
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ds = spoken.load(a.split, a.root)
    for path in a.models:
        pack = load_checkpoint(path, device=device)
        d = evaluate(pack.model, ds, device, a.batch, a.block)
        dest = a.out / path.stem / (a.split + ".npz")
        store(dest, **d)
        metrics = report(d)
        report_data = dict(
            model=pack.info["sha256"],
            split=a.split,
            sha256=digest(dest),
            source=digest(spoken_data.INDEX),
            batch=a.batch,
            block=a.block,
            ks=K,
            evaluator=digest(Path(__file__)),
            metrics=metrics,
        )
        dest.with_suffix(".json").write_text(
            json.dumps(report_data, indent=2, allow_nan=False) + "\n"
        )
        print(
            path.stem,
            a.split,
            {
                k: round(100 * v["recall"][0], 3)
                for k, v in metrics.items()
                if k.startswith(("predict", "both"))
            },
            flush=True,
        )
        del pack


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--split", choices=PARTS, default="dev")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--root", type=Path, default=spoken_data.ROOT)
    p.add_argument("--out", type=Path, default=audit.ROOT / "spoken")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--block", type=int, default=512)
    run(p.parse_args())
