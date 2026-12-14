"""Test whether a frozen forecast can be corrected with a goal from a different sensor.

This is a supervised readout study. A residual network with no access to the
instruction learns the passive error. A separate bilinear interaction predicts
what remains. Goal training never changes the passive prediction or encoder.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fiber.multimodal import load_checkpoint

from . import (
    audit,
    bridge,
    bridge_data,
    bridge_eval,
    joint_lock,
    narration_data,
    narration_eval,
    narration_train,
    tables,
    train,
)
from .download import digest
from .robot_data import ensure, store

PILOT = "ground_spoken_future"
MAIN = "fiber13_s0"
PARENTS = (PILOT, MAIN)
SEEDS = (817, 341, 1709)
ARMS = ("full", "history", "forecast")
STRENGTH = (0.0, 0.25, 0.5, 1.0)
CUES = ("written", "audio_1", "audio_2", "via_text_1", "via_text_2")
CACHE = Path("scratch/cue_probe")
RESULTS = audit.ROOT / "cue_probe"
ROOT = audit.MODELS / "cue_probe"
LOCK = audit.PAPER / "frozen/cue_probe.json"
EPOCHS = 96
BATCH = 384
WIDTH = 256


def path(name, arm, seed):
    ensure(name in PARENTS and arm in ARMS and seed in SEEDS, "Probe identity")
    return ROOT / f"{name}_{arm}_{seed}.pt"


def version():
    return {
        p.name: digest(p)
        for p in (
            Path(__file__),
            Path(bridge.__file__),
            Path(narration_eval.__file__),
            bridge_data.INDEX,
            narration_data.INDEX,
            narration_train.INDEX,
        )
    }


def authorize(name, part):
    ensure(name in PARENTS and part in ("train", "dev", "test"), "Unknown split")
    if part == "test":
        ensure(
            joint_lock.LOCK.is_file() and LOCK.is_file(),
            "Register both studies before test extraction",
        )
        ensure(audit.record(LOCK)["source"] == version(), "Probe change after registration")
    return tables.identity(name)


def history(prefix):
    """Missing lagged readings get zero difference and an explicit validity flag."""
    s = prefix["state"]
    ok = s.present[:, -8:]
    x = s.values[:, -8:]
    ensure(ok.size(1) == 8 and ok[:, -1].all(), "Eight lag slots and a current pose required")
    return torch.cat((torch.where(ok[:, :, None], x, x[:, -1:]), ok[:, :, None]), 2)


def read(model, prefix):
    memory = model.observe(prefix)
    f = model.predict(
        memory, [("state", bridge.HORIZON), ("rgb", bridge.HORIZON), ("text", 0), ("audio", 0)]
    )
    return dict(
        hist=history(prefix),
        pooled=memory.slots.mean(1),
        latent=f.latent[:, :2],
        passive=f.values[:, 0, :7],
    )


@torch.inference_mode()
def extract(name, part, device):
    sha = authorize(name, part)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bundle = load_checkpoint(audit.MODELS / (name + ".pt"), device=device, sha256=sha)
    m = bundle.model
    ds = bridge.load(part)
    d = ds.clips
    ensure(ds.calibration == bundle.calibration["bridge"], "Calibration mismatch")
    audio = (
        np.moveaxis(narration_train.load(), 1, 0)
        if part == "train"
        else narration_data.load("bridge", part)
    )
    words, voices = narration_eval.sentence_bank(m, d["text"], audio, device)
    cues = torch.stack([words[0], voices[0][0], voices[1][0], voices[0][1], voices[1][1]], 1)
    out = dict(cues=cues.cpu().numpy(), **{k: d[k] for k in bridge_eval.META})
    parts = {}
    for i in range(0, len(d["episode"]), 128):
        rows = np.arange(i, min(i + 128, len(d["episode"])))
        clip = ds.observe(rows, device)
        v = read(m, bridge.prefix(clip))
        v["target"] = clip["state"].values[:, -1]
        for k, x in v.items():
            parts.setdefault(k, []).append(x.cpu().numpy())
    out.update({k: np.concatenate(v) for k, v in parts.items()})
    file = CACHE / name / (part + ".npz")
    store(file, **out)
    meta = dict(name=name, sha256=sha, part=part, source=version(), arrays=digest(file))
    file.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print("extracted", name, part, len(out["label"]), flush=True)


def cached(name, part):
    sha = authorize(name, part)
    file = CACHE / name / (part + ".npz")
    ensure(
        audit.record(file.with_suffix(".json"))
        == dict(name=name, sha256=sha, part=part, source=version(), arrays=digest(file)),
        "Stale feature cache",
    )
    return audit.arrays(file)


def features(data, arm):
    """Three matched readouts with the same dimensions and initial weights.

    History has no information from the frozen network except the cue. Forecast
    additionally gets the passive output, and full gets the slot and query features.
    """
    ensure(arm in ARMS, "Unknown readout")
    x = torch.from_numpy(data["hist"]).float()
    v = x[:, :, :7]
    rate = v[:, -1:] - v[:, :-1]
    current = v[:, -1]
    origin = current if arm == "history" else torch.from_numpy(data["passive"])
    local = torch.cat([current, origin - current, rate.flatten(1), x[:, :, 7]], dim=-1)
    z = torch.from_numpy(data["latent"])
    extra = torch.cat([torch.from_numpy(data["pooled"]).float(), z[:, 1], z[:, 0]], dim=1)
    if arm != "full":
        extra = torch.zeros_like(extra)
    return torch.cat((local, extra), 1), origin


class Readout(nn.Module):
    """The interaction is exactly zero for a zero cue. No bias in either projection."""

    def __init__(self, n):
        super().__init__()
        self.base = nn.Sequential(
            nn.Linear(n, WIDTH),
            nn.LayerNorm(WIDTH),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(WIDTH, WIDTH),
            nn.LayerNorm(WIDTH),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.passive = nn.Linear(WIDTH, 7)
        self.scene = nn.Sequential(
            nn.Linear(n, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.25), nn.Linear(128, 128)
        )
        self.goal = nn.Sequential(nn.Linear(128, 128, bias=False), nn.Dropout(0.25))
        self.contact = nn.Linear(128, 7, bias=False)
        self.register_buffer("center", torch.zeros(n))
        self.register_buffer("scale", torch.ones(n))

    def normalize(self, x):
        return (x - self.center) / self.scale

    def forward(self, x, goal):
        base = self.passive(self.base(x))
        interaction = self.goal(goal * 11.0) * self.scene(x)
        return base, self.contact(interaction)


def objective(base, correction, y):
    residual = y - base
    err = residual.detach() - correction
    return residual.abs().mean() + F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.04)


def fit(data, arm, seed):
    torch.manual_seed(seed)
    x, origin = features(data, arm)
    z = torch.from_numpy(data["cues"])
    y = torch.from_numpy(data["target"]) - origin
    labels = torch.as_tensor(data["label"], dtype=torch.long)
    model = Readout(x.size(1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.05)
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(0.001))
    a = model.normalize(x)
    trace = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        sums = np.zeros(2)
        for ix in torch.randperm(len(a)).split(BATCH):
            query = torch.randint(0, len(CUES), (len(ix),))
            base, change = model(a[ix], z[labels[ix], query])
            loss = objective(base, change, y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sums += np.array([loss.item(), norm.item()]) * len(ix)
        trace.append((sums / len(a)).tolist())
        if epoch in (48, 80):
            for group in opt.param_groups:
                group["lr"] *= 0.35
        if epoch % 24 == 0:
            print(arm, seed, epoch, trace[-1], flush=True)
    return model.eval(), trace


def train_all(name, arms, seeds):
    data = cached(name, "train")
    ensure(len(data["label"]) == 40702, "Training clips")
    for arm in arms:
        for seed in seeds:
            file = path(name, arm, seed)
            ensure(not file.exists(), "Probe already exists")
            model, trace = fit(data, arm, seed)
            spec = dict(
                name=name,
                model=tables.identity(name),
                source=version(),
                arm=arm,
                seed=seed,
                examples=len(data["label"]),
                batch=BATCH,
                epochs=EPOCHS,
                cache=digest(CACHE / name / "train.npz"),
                trace=trace,
            )
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open("xb") as output:
                torch.save(dict(spec=spec, state=model.state_dict()), output)
            print("saved", file, digest(file), flush=True)


def restore(name, arm, seed):
    file = path(name, arm, seed)
    record = torch.load(file, map_location="cpu", weights_only=True)
    spec = record["spec"]
    trace = np.array(spec["trace"])
    ensure(
        trace.shape == (EPOCHS, 2) and np.isfinite(trace).all() and np.all(trace >= 0),
        "Training log",
    )
    ensure(
        spec
        == dict(
            name=name,
            model=tables.identity(name),
            source=version(),
            arm=arm,
            seed=seed,
            examples=40702,
            batch=BATCH,
            epochs=EPOCHS,
            cache=spec["cache"],
            trace=spec["trace"],
        ),
        "Wrong probe",
    )
    model = Readout(71 + 192 + 128 * 2)
    model.load_state_dict(record["state"], strict=True)
    ensure(
        model.scale.min() >= 0.001
        and all(torch.isfinite(x).all() for x in model.state_dict().values()),
        "Nonfinite probe",
    )
    return model.eval(), dict(
        cache=spec["cache"], digest=digest(file), count=sum(x.numel() for x in model.parameters())
    )


@torch.inference_mode()
def errors(model, data, arm):
    x, origin = features(data, arm)
    a = model.normalize(x)
    y = torch.from_numpy(data["target"]) - origin
    label = data["label"]
    alt = bridge_eval.indices(data["session"], label)[0]
    cues = torch.from_numpy(data["cues"])
    values = []
    for indices in (label, label[alt]):
        for j in range(len(CUES)):
            base, delta = model(a, cues[indices, j])
            values.append(
                torch.stack([((base + alpha * delta) - y).abs().mean(1) for alpha in STRENGTH], 1)
            )
    return torch.stack(values, 1).reshape(len(x), 2, len(CUES), len(STRENGTH)).numpy()


def score(name, part, arms, seeds):
    ensure(part in ("dev", "test"), "Evaluation only")
    data = cached(name, part)
    path = RESULTS / name / part
    store(
        path / "rows.npz",
        **{k: data[k] for k in bridge_eval.META},
        parent=np.abs(data["target"] - data["passive"]).mean(1),
    )
    for arm in arms:
        for seed in seeds:
            model, record = restore(name, arm, seed)
            if part == "test":
                ensure(
                    audit.record(LOCK)["models"][name][arm][str(seed)] == record,
                    "Unregistered weights",
                )
            out = errors(model, data, arm)
            file = path / f"{arm}_{seed}.npz"
            store(file, errors=out)
            receipt = dict(
                probe=record, part=part, errors=digest(file), rows=digest(path / "rows.npz")
            )
            file.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
            print("scored", name, part, arm, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=PARENTS)
    p.add_argument("action", choices=("extract", "fit", "score"))
    p.add_argument("--split", choices=("train", "dev", "test"), required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    if args.action == "extract":
        extract(args.model, args.split, torch.device(args.device))
    elif args.action == "fit":
        ensure(args.split == "train", "Training only")
        train_all(args.model, args.arms, args.seeds)
    else:
        score(args.model, args.split, args.arms, args.seeds)
