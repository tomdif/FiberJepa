"""Fit one input agreement rule to a frozen joint predictor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from fiber.multimodal import load_checkpoint
from fiberjepa import agreement

from . import agreement_data as data
from . import audit, tables, train
from .download import digest
from .robot_data import ensure, store

VARIANTS = ("predictive", "direct", "transfer")
STEPS = 3600
BATCH = 128
LR = 0.002
ROOT = audit.ROOT / "agreement"
PREFIX = "agree11"
PARENT = "unified_s0"


def definition(model, variant, panels):
    selected = [k for k in data.DOMAINS if variant != "transfer" or k not in data.SKIP]
    return dict(
        parent=model,
        weight=tables.identity(model),
        variant=variant,
        steps=STEPS,
        rate=LR,
        batch=BATCH,
        seed=data.SEED,
        training={k: data.fingerprint(panels[k]) for k in selected},
        files={k: audit.pack_hash(k, "train") for k in selected},
        code={p.name: digest(p) for p in map(Path, (__file__, data.__file__, agreement.__file__))},
    )


def train_one(spec, panels):
    torch.manual_seed(data.SEED)
    net = agreement.AgreementHead(direct=spec["variant"] == "direct")
    generator = torch.Generator().manual_seed(data.SEED + 1)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    trace = []
    sources = list(spec["training"])
    for i in range(STEPS):
        name = sources[i % len(sources)]
        features = panels[name].features
        m = features.shape[2]
        ix = torch.randint(len(features), (BATCH,), generator=generator)
        y = torch.randint(1, m + 1, (BATCH,), generator=generator)
        y[: BATCH // 2] = 0
        valid = torch.ones(BATCH, m, dtype=torch.bool)
        lr = train.schedule(i, STEPS, LR)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        logits = net.classify(features[ix, y], valid)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        trace.append(
            [
                float(loss.detach()),
                float(norm),
                float(lr),
                float((logits.argmax(1) == y).float().mean()),
            ]
        )
    ensure(all(torch.isfinite(x).all() for x in net.parameters()), "Invalid weights")
    return net.eval(), trace


def save_fit(panels, model, prefix):
    for variant in VARIANTS:
        spec = definition(model, variant, panels)
        name = prefix + "_" + variant
        dest = audit.MODELS / (name + ".pt")
        log = ROOT / name / "train.json"
        ensure(not dest.exists() and not log.exists(), "Do not overwrite a fit")
        net, trace = train_one(spec, panels)
        count = sum(p.numel() for p in net.parameters())
        train.store(
            dest,
            dict(format="fiber-agreement-v1", model=net.state_dict(), config=spec, count=count),
        )
        record = dict(spec=spec, count=count, sha256=digest(dest), trace=trace)
        log.parent.mkdir(exist_ok=True, parents=True)
        with log.open("x") as f:
            json.dump(record, f, allow_nan=False, separators=(",", ":"))
        print(name, count, trace[-1], flush=True)


def restore(name, model, expected):
    file = audit.MODELS / (name + ".pt")
    ensure(digest(file) == expected, "Changed head")
    packet = torch.load(file, map_location="cpu", weights_only=True)
    spec = packet["config"]
    ensure(
        packet["format"] == "fiber-agreement-v1"
        and spec["parent"] == model
        and spec["weight"] == tables.identity(model),
        "Wrong predictor",
    )
    head = agreement.AgreementHead(direct=spec["variant"] == "direct")
    head.load_state_dict(packet["model"], strict=True)
    ensure(all(torch.isfinite(p).all() for p in head.parameters()), "Nonfinite head")
    return head.eval(), spec


@torch.inference_mode()
def probabilities(head, panel):
    features = panel.features
    n, c, m = features.shape[:3]
    output = []
    for block in features.flatten(0, 1).split(256):
        valid = torch.ones(len(block), m, dtype=torch.bool)
        output.append(head.classify(block, valid).softmax(1))
    return torch.cat(output).reshape(n, c, c).numpy()


def score_panels(panels, split, model, prefix, lock=None):
    for variant in VARIANTS:
        name = prefix + "_" + variant
        digest_expected = (
            audit.record(ROOT / name / "train.json")["sha256"]
            if lock is None
            else lock[name]["sha256"]
        )
        head, spec = restore(name, model, digest_expected)
        ensure(spec["variant"] == variant, "Wrong assignment")
        for key, panel in panels.items():
            dest = ROOT / name / split / (key + ".npz")
            pred = probabilities(head, panel)
            store(dest, prediction=pred, **panel.tracking)
            meta = dict(
                name=name,
                variant=variant,
                source=key,
                split=split,
                parent=model,
                model=digest_expected,
                data=audit.pack_hash(key.split("_")[0], split),
                sha256=digest(dest),
                **data.fingerprint(panel),
            )
            tables.setfile(dest.with_suffix(".json"), meta, not dest.with_suffix(".json").exists())
            correct = pred.argmax(2)
            print(
                split,
                name,
                key,
                round(float((correct[:, 0] == 0).mean()), 4),
                round(float((correct[:, 1:] == torch.arange(1, pred.shape[-1]).numpy()).mean()), 4),
                flush=True,
            )


def run(a):
    device = torch.device(a.device)
    train.setup(device, data.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bundle = load_checkpoint(a.model, device=device, sha256=tables.identity(a.model.stem))
    lock = None
    if a.split == "test":
        lock = audit.record(audit.PAPER / "frozen" / (a.prefix + ".json"))
    panels = {}
    for name in data.DOMAINS:
        panels[name] = data.encode(bundle, name, a.split, device, a.cache)
        print(name, data.fingerprint(panels[name]), flush=True)
    if a.split == "train":
        save_fit(panels, a.model.stem, a.prefix)
    else:
        panels["soundact_same"] = data.encode(
            bundle, "soundact", a.split, device, a.cache, within=True
        )
        score_panels(panels, a.split, a.model.stem, a.prefix, lock)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=audit.MODELS / (PARENT + ".pt"))
    p.add_argument("--prefix", default=PREFIX)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cache", type=Path, default=Path("scratch/media59"))
    p.add_argument("--split", choices=("train", "dev", "test"), required=True)
    run(p.parse_args())
