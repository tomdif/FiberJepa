"""Held-out session retrieval and demonstration completion with hidden suffixes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, load_checkpoint

from . import audit, bridge, bridge_data, spoken_eval, tables, train
from .download import digest
from .robot_data import ensure, store

BATCH = 32
ROOT = audit.ROOT / "bridge"
PARTS = ("dev", "test")
RANKS = (*bridge.VIEWS, "direct_primary", "direct_full", "from_text")
CONDITIONS = ("passive", "guided", "swapped", "persist")
META = ("episode", "session", "label", "familiar", "times", "rgb_valid", "wrist_valid")


def protocol(part):
    return dict(
        split=part,
        source=digest(bridge_data.INDEX),
        batch=BATCH,
        lead=bridge.HORIZON,
        views=list(bridge.VIEWS),
        loader=digest(Path(bridge.__file__)),
        evaluator=digest(Path(__file__)),
        ranks=digest(Path(spoken_eval.__file__)),
    )


def indices(session, label):
    """Pick a distinct cue from the same recording session whenever possible.

    Return all within-session pairs whose correct labels differ. A joint
    assignment compares the sum of two correct scores with the two swaps.
    """
    ensure(len(set(label)) > 1, "No alternative text")
    i, j = np.triu_indices(len(label), 1)
    take = (session[i] == session[j]) & (label[i] != label[j])
    alt = np.empty_like(label)
    for row, k in enumerate(label):
        valid = np.flatnonzero((session == session[row]) & (label != k))
        if not len(valid):
            valid = np.flatnonzero(label != k)
        after = valid.searchsorted(row)
        alt[row] = valid[after % len(valid)]
    return alt, i[take], j[take]


def scored(pred, key, answer):
    scores = pred @ key.T
    ensure(torch.isfinite(scores).all(), "Nonfinite affinity")
    return scores, spoken_eval.rank(scores, answer).cpu().numpy()


def encode(model, obs, target):
    m = model.observe(obs)
    return model.encoder.embed(m), model.predict(m, [(target, 0)]).latent[:, 0]


def future(model, x, correct, wrong):
    """No command program and no frame after the prediction origin reaches memory."""
    early = bridge.prefix(x)
    memory = model.observe(early)
    target = x["state"].values[:, -1]
    readings = {k: Signal.now(x[k].values[:, -1]) for k in ("state", "rgb")}
    result = {"target_" + k: model.target({k: s}) for k, s in readings.items()}
    q = [("state", bridge.HORIZON), ("rgb", bridge.HORIZON)]
    for name, cue in (("passive", None), ("guided", correct), ("swapped", wrong)):
        f = model.predict(memory, q, cue=cue)
        result["error_" + name] = (f.values[:, 0, : target.size(1)] - target).abs()
        result["state_" + name], result["rgb_" + name] = f.latent.unbind(1)
    result["error_persist"] = (early["state"].values[:, -1] - target).abs()
    result["state_persist"] = model.target({"state": Signal.now(early["state"].values[:, -1])})
    img = early["rgb"]
    pos = torch.arange(img.present.size(1), device=target.device)
    last = torch.where(img.present, pos, -1).amax(1)
    ensure((last >= 0).all(), "Missing primary view")
    y = img.values[torch.arange(len(last), device=last.device), last]
    result["rgb_persist"] = model.target({"rgb": Signal.now(y)})
    return result


@torch.inference_mode()
def evaluate(model, ds, device):
    data = ds.clips
    n = len(data["episode"])
    m = len(data["text"])
    index = np.arange(n)
    alt, i, j = indices(data["session"], data["label"])
    text = [
        encode(model, {"text": ds.sentence(np.arange(k, min(k + BATCH, m)), device)}, "rgb")
        for k in range(0, m, BATCH)
    ]
    key = torch.cat([t[0] for t in text])
    scene = torch.cat([t[1] for t in text])
    labels = torch.as_tensor(data["label"], device=device)
    answers = labels[:, None] == torch.arange(m, device=device)[None]
    saved = {k: data[k] for k in META}
    saved["alternative"] = alt
    saved["left"], saved["right"] = i, j
    embeddings = {}
    for start in range(0, n, BATCH):
        r = index[start : start + BATCH]
        observation = ds.observe(r, device)
        batch = future(model, observation, key[labels[r]], key[labels[alt[r]]])
        for view in bridge.VIEWS:
            clip, pred = encode(model, bridge.transform(observation, view), "text")
            batch[view] = pred
            if view in ("full", "primary"):
                batch["direct_" + view] = clip
        for name, v in batch.items():
            embeddings.setdefault(name, []).append(v)
    vectors = {k: torch.cat(v) for k, v in embeddings.items()}
    ii, jj = (torch.as_tensor(ids, device=device) for ids in (i, j))
    for name in RANKS:
        if name == "from_text":
            _, saved["rank_" + name] = scored(scene, vectors["direct_primary"], answers.T)
            continue
        scores, saved["rank_" + name] = scored(vectors[name], key, answers)
        own = scores[ii, labels[ii]] + scores[jj, labels[jj]]
        swap = scores[ii, labels[jj]] + scores[jj, labels[ii]]
        saved["pair_" + name] = (own - swap).cpu().numpy()
    exact = torch.eye(n, device=device, dtype=torch.bool)
    for condition in CONDITIONS:
        saved["error_" + condition] = vectors["error_" + condition].cpu().numpy()
        for k in ("state", "rgb"):
            _, saved["rank_" + k + "_" + condition] = scored(
                vectors[k + "_" + condition], vectors["target_" + k], exact
            )
    return saved


def run(a):
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ds = bridge.load(a.split, a.root)
    info = protocol(a.split)
    for path in a.models:
        name = path.stem
        ensure(
            a.split != "test" or name != "partial4096" and not name.startswith("ground_"),
            "Pilots are development only",
        )
        bundle = load_checkpoint(path, device=device, sha256=tables.identity(name))
        ensure(
            bundle.calibration.get("bridge", ds.calibration) == ds.calibration, "Changed scaling"
        )
        data = evaluate(bundle.model, ds, device)
        file = a.out / name / (a.split + ".npz")
        store(file, **data)
        record = dict(protocol=info, model=bundle.info["sha256"], sha256=digest(file))
        extra = file.with_suffix(".json")
        if not extra.exists():
            with extra.open("x") as f:
                f.write(json.dumps(record, indent=2) + "\n")
        ensure(audit.record(extra) == record, "Different ledger")
        print(
            name,
            a.split,
            "retrieval",
            spoken_eval.hits(data["rank_full"]).mean(0),
            "absolute error",
            {k: round(float(data["error_" + k].mean()), 5) for k in CONDITIONS},
            flush=True,
        )
        del bundle


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--root", type=Path, default=bridge_data.ROOT)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--split", choices=PARTS, default="dev")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())
