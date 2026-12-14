"""Learn to distinguish switched streams using the same sensor roles in every source."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from fiber.multimodal import Signal, load_checkpoint
from fiber.multimodal.signals import STREAMS
from fiberjepa import agreement, relations

from . import agreement_data as data
from . import agreement_fit as first
from . import audit, droid_more, streams, tables, train
from .download import digest
from .robot_data import ensure, store

STEPS = 5400
RATE = 0.001
EDGE_WEIGHT = 0.2
PREFIX = "relations11"
ROOT = audit.ROOT / "relations"
REGISTRY = audit.PAPER / "frozen" / (PREFIX + ".json")


class Collection(NamedTuple):
    panel: data.Panel
    nodes: relations.Nodes


def collection(ds, split, model, *, within=False):
    rows, tracking = data.layout(ds, split, within=within)
    matrix = []
    signals = []
    with torch.no_grad():
        for x in rows.split(data.CHUNK):
            w = ds.window(x)
            h = w.history
            if w.label is not None:
                h["text"] = Signal.now(ds.tokens[w.label.long()])
            base = agreement.describe(model, h)
            matrix.append(data.interferences(base).cpu())
            signals.append(relations.nodes(base, h))
    packed = relations.Nodes(
        *(torch.cat([v[j] for v in signals]).cpu() for j in range(3)), base.kinds.cpu()
    )
    names = tuple(k for k in STREAMS if k in h)
    return Collection(data.Panel(torch.cat(matrix), tracking, names), packed)


def batch(dataset, rows, swapped):
    """Use the same intervention for both the pair features and individual signals."""
    key, raw, seen, kinds = dataset.nodes
    i = torch.arange(len(kinds))
    missing = swapped[:, None] == i[None] + 1
    source = rows[:, None] ^ missing.long()
    nodes = relations.Nodes(*(v[source, i] for v in (key, raw, seen)), kinds)
    return nodes, dataset.panel.features[rows, swapped], missing


def objective(net, dataset, rows, y):
    nodes, pairs, changed = batch(dataset, rows, y)
    score, edges = net(nodes, pairs)
    # A directed pair is contradicted when exactly one of its ends was replaced.
    flags = changed[:, None] ^ changed[:, :, None]
    use = ~torch.eye(len(nodes.kinds), dtype=torch.bool)
    per_edge = F.binary_cross_entropy_with_logits(edges[:, use], flags[:, use].float())
    locate = F.cross_entropy(score, y)
    return locate + EDGE_WEIGHT * per_edge, locate, per_edge


def code():
    return {
        p.name: digest(p)
        for p in map(Path, (__file__, relations.__file__, agreement.__file__, data.__file__))
    }


def specification(mode, parent, sets, latent):
    selected = [k for k in data.DOMAINS if mode != "transfer" or k not in data.SKIP]
    return dict(
        parent=parent,
        weight=tables.identity(parent),
        steps=STEPS,
        mode=mode,
        rate=RATE,
        edge=EDGE_WEIGHT,
        seed=data.SEED,
        batch=first.BATCH,
        latent=latent,
        training={k: data.fingerprint(sets[k].panel) for k in selected},
        files={k: audit.pack_hash(k, "train") for k in selected},
        code=code(),
    )


def fit(spec, sets, name):
    target = audit.MODELS / (name + ".pt")
    log = ROOT / name / "train.json"
    ensure(not target.exists() and not log.exists(), "Do not overwrite a fit")
    torch.manual_seed(spec["seed"])
    g = torch.Generator().manual_seed(spec["seed"] + 1)
    net = relations.RelationHead(spec["latent"], spec["mode"])
    opt = torch.optim.AdamW(net.parameters(), lr=spec["rate"], weight_decay=0.01)
    sources = list(spec["training"])
    history = []
    size = spec["batch"]
    for i in range(spec["steps"]):
        current = sets[sources[i % len(sources)]]
        rate = train.schedule(i, spec["steps"], spec["rate"])
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        n, c = current.panel.features.shape[:2]
        rows = torch.randint(n, (size,), generator=g)
        y = torch.randint(1, c, (size,), generator=g)
        y[: size // 2] = 0
        cost, locate, edges = objective(net, current, rows, y)
        cost.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        history.append([float(v.detach()) for v in (cost, locate, edges, norm)] + [float(rate)])
        if (i + 1) % 900 == 0:
            print(name, i + 1, np.mean(history[-180:], 0).round(5), flush=True)
    count = sum(p.numel() for p in net.parameters())
    ensure(all(torch.isfinite(v).all() for v in net.parameters()), "Nonfinite readout")
    train.store(
        target, dict(format="fiber-relations-v1", spec=spec, count=count, model=net.state_dict())
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x") as f:
        json.dump(
            dict(spec=spec, count=count, sha256=digest(target), trace=history),
            f,
            allow_nan=False,
            separators=(",", ":"),
        )


def restore(name, parent, sha):
    file = audit.MODELS / (name + ".pt")
    ensure(digest(file) == sha, "Readout digest")
    packet = torch.load(file, map_location="cpu", weights_only=True)
    spec = packet["spec"]
    ensure(
        packet["format"] == "fiber-relations-v1"
        and spec["parent"] == parent
        and spec["weight"] == tables.identity(parent),
        "Wrong parent",
    )
    head = relations.RelationHead(spec["latent"], spec["mode"])
    head.load_state_dict(packet["model"], strict=True)
    ensure(all(torch.isfinite(p).all() for p in head.parameters()), "Invalid readout")
    return head.eval(), spec


@torch.inference_mode()
def score(sets, part, parent, prefix, *, fresh=False):
    frozen = audit.record(REGISTRY) if part == "test" else None
    own = {}
    for mode in relations.MODES:
        name = prefix + "_" + mode
        sha = (frozen[name] if frozen else audit.record(ROOT / name / "train.json"))["sha256"]
        net, spec = restore(name, parent, sha)
        ensure(spec["mode"] == mode, "Different readout")
        own[name] = (sha, net)
    if fresh:
        prior = first.PREFIX + "_predictive"
        old = audit.record(audit.PAPER / "frozen" / (first.PREFIX + ".json"))[prior]
        own[prior] = (old["sha256"], first.restore(prior, parent, old["sha256"])[0])
    for k, ds in sets.items():
        print(k, part, flush=True)
        for name, (sha, head) in own.items():
            n, c = ds.panel.features.shape[:2]
            if isinstance(head, agreement.AgreementHead):
                prediction = first.probabilities(head, ds.panel)
            else:
                out = []
                for linear in torch.arange(n * c).split(256):
                    nodes, pairs, _ = batch(ds, linear // c, linear % c)
                    logits, _ = head(nodes, pairs)
                    out.append(logits.softmax(-1))
                prediction = torch.cat(out).unflatten(0, (n, c)).numpy()
            file = ROOT / name / (("fresh_" if fresh else "") + part) / (k + ".npz")
            store(file, prediction=prediction, **ds.panel.tracking)
            key = (
                audit.record(droid_more.INDEX)[part]["sha256"]
                if fresh
                else audit.pack_hash(k.split("_")[0], part)
            )
            info = dict(
                parent=parent,
                weight=tables.identity(parent),
                head=sha,
                source=key,
                sha256=digest(file),
                **data.fingerprint(ds.panel),
            )
            tables.setfile(file.with_suffix(".json"), info, not file.with_suffix(".json").exists())
            chosen = prediction.argmax(2)
            print(
                name,
                round(float((chosen[:, 0] == 0).mean()), 4),
                round(float((chosen[:, 1:] == np.arange(1, c)).mean()), 4),
                flush=True,
            )


def run(a):
    device = torch.device(a.device)
    train.setup(device, data.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parent = a.model.stem
    bundle = load_checkpoint(a.model, device=device, sha256=tables.identity(parent))
    part = a.split
    if part == "test":
        ensure(REGISTRY.is_file(), "Freeze readouts before test")
    panels = {}
    for k in data.DOMAINS:
        stats = None if part == "train" else bundle.calibration[k].stats
        ds = streams.load(
            k, part, device=device, stats=stats, cache=a.cache if part == "train" else None
        )
        ensure(ds.stats == bundle.calibration[k].stats, "Calibration mismatch")
        panels[k] = collection(ds, part, bundle.model)
        print(k, data.fingerprint(panels[k].panel), flush=True)
        if k == "soundact" and part != "train":
            panels[k + "_same"] = collection(ds, part, bundle.model, within=True)
        del ds
    if part == "train":
        for mode in relations.MODES:
            fit(
                specification(mode, parent, panels, bundle.model.config.latent),
                panels,
                a.prefix + "_" + mode,
            )
    else:
        score(panels, part, parent, a.prefix)
        ds = droid_more.load(part, bundle.calibration["droid"].stats, device)
        score({"droid": collection(ds, part, bundle.model)}, part, parent, a.prefix, fresh=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=audit.MODELS / (first.PARENT + ".pt"))
    p.add_argument("--prefix", default=PREFIX)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cache", type=Path, default=Path("scratch/media59"))
    p.add_argument("--split", choices=("train", "dev", "test"), required=True)
    run(p.parse_args())
