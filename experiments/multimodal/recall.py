"""Score predictions in the shared embedding space, with no fitted probes.

Compare each target with measurements from 31 other episodes, then with
other moments from its own episode. Both tests share the same prediction.
Use fractional credit for exact ties, including repeated contact readings.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, load_checkpoint

from . import evaluate as ev
from . import streams
from .download import digest
from .robot_data import ensure, store
from .train import setup


def local_gallery(groups, width):
    """Require comparable episodes. First column is always the query's paired target."""
    bins = defaultdict(list)
    for j, g in enumerate(groups):
        bins[int(g)].append(j)
    subset, rows = [], []
    for locations in bins.values():
        if len(locations) != width:
            continue
        for i in locations:
            subset.append(i)
            rows.append([i, *[k for k in locations if i != k]])
    ensure(len(rows) > 0, "No complete groups for time matching")
    return np.asarray(subset), np.asarray(rows)


def paired_copy(x):
    return Signal.now(x.values[:, -1])


def image_pairs(keys):
    for a, b in (("rgb", "state"), ("rgb", "wrist"), ("rgb", "audio"), ("state", "touch")):
        if a in keys and b in keys:
            yield a, b


def measurements(model, w, text):
    def single(k, x):
        return model.observe({k: x}, check=False)

    def code(m):
        return model.encoder.embed(m)

    def predict(m, target, horizon=0, cue=None):
        return model.predict(m, [(target, horizon)], cue=cue, check=False).latent[:, 0]

    def send(name, tensor):
        outputs[name] = ev.cpu(tensor)

    outputs = {}
    # Every source is encoded on its own, irrespective of the full-context call.
    sensors = {k: single(k, paired_copy(x)) for k, x in w.history.items() if k != "action"}
    if text is not None:
        source = "rgb" if "rgb" in sensors else "audio" if "audio" in sensors else "state"
        encoded = single(source, w.history[source]) if source == "state" else sensors[source]
        z = code(encoded)
        # A query starting at text has no access to its paired image or word clip.
        prompts = predict(text, source)
        q = predict(encoded, "text")
        for key, x, y in (
            ("label_from_" + source, q, code(text)),
            (source + "_from_label", z, prompts),
            ("direct_label", z, code(text)),
        ):
            scores = x @ y.T
            matched = scores.gather(1, w.label[:, None])
            credit = (matched == scores.amax(1, keepdim=True)).float() / (scores == matched).sum(
                1, keepdim=True
            )
            send(key, credit[:, 0])
    if "state" not in sensors:
        return outputs
    for k, m in sensors.items():
        send("target_" + k, code(m))
    for a, b in image_pairs(sensors):
        for first, last in ((a, b), (b, a)):
            send(first + "_to_" + last, predict(sensors[first], last))
            send("direct_" + first + "_to_" + last, code(sensors[first]))
    memory = model.observe(w.history, check=False)
    asks = [(k, 8) for k in sensors]
    full = model.predict(memory, asks, w.plan, check=False)
    if w.plan is not None:
        simpler = model.predict(memory, asks, w.plan, check=False, aggregate_only=True)
    for j, k in enumerate(sensors):
        y = w.future[k]
        if k in ("state", "touch"):
            y = y[:, -1]
        gold = model.target({k: Signal.now(y)}, check=False)
        target = "future_" + k
        send("target_" + target, gold)
        send("full_to_" + target, full.latent[:, j])
        send("copy_to_" + target, code(sensors[k]))
        if w.plan is not None:
            send("mean_to_" + target, simpler.latent[:, j])
        if k in ("audio", "touch"):
            masked = {name: s for name, s in w.history.items() if name != k}
            missing = model(masked, [(k, 8)], w.plan, check=False)
            send("missing_to_" + target, missing.latent[:, 0])
    if w.plan is not None:
        # As in the inverse task, provide the measured goal or its written
        # specification. Never include a future command as a prediction input.
        y = w.future["state"][:, -1]
        goal = model.target({"state": Signal.now(y)}, check=False)
        if text is not None:
            goal = code(text).index_select(0, w.label)
        send("target_action", model.target({"action": Signal(w.plan)}, check=False))
        send("goal_to_action", predict(memory, "action", 8, goal))
        send("none_to_action", predict(memory, "action", 8))
    return outputs


@torch.inference_mode()
def evaluate(model, ds, batch):
    rows = ev.choose(ds)
    chunks = []
    text = model.observe({"text": Signal.now(ds.tokens)}) if ds.tokens is not None else None
    for ids in torch.as_tensor(rows, device=ds.device).split(batch):
        chunks.append(measurements(model, ds.window(ids), text))
    features = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    group = "episode" if "episode" in ds.data else "speaker"
    clusters = ds.data[group].cpu().numpy()[rows]
    if ds.name == "shear":
        clusters = clusters // 2
    data = {"row": rows, "cluster": clusters}
    metrics = {}
    ranks = {}
    if group == "episode":
        ids = ev.gallery(clusters)
        keep, local = local_gallery(clusters, 2 if ds.name == "shear" else ev.WINS)
        data["within_row"] = keep
        data["within_cluster"] = clusters[keep]
    for name, value in features.items():
        if value.ndim == 1:
            data[name] = value
            metrics[name] = value.mean(dtype=np.float64).item()
            continue
        ranks[name] = ev.effective_rank(value)
        if name.startswith("target_"):
            continue
        target = features["target_" + name.split("_to_", 1)[1]]
        for prefix, query, idx in (("across_", value, ids), ("within_", value[keep], local)):
            key = prefix + name
            data[key] = ev.ranks(query, target, idx)
            metrics[key] = data[key].mean(dtype=np.float64).item()
    return data, metrics, ranks


def run(a):
    setup(torch.device(a.device), 0)
    pack = load_checkpoint(a.model, device=a.device)
    names = a.domains or [name for name in pack.calibration if name in streams.ALL]
    if a.split == "extra":
        names = [n for n in names if n in ev.SETS.values()]
    for name in names:
        split = a.split if a.split != "extra" else next(s for s, n in ev.SETS.items() if n == name)
        ds = streams.load(
            name,
            split,
            root=a.root,
            device=a.device,
            stats=pack.calibration[name].stats,
            verify=not a.repacked,
        )
        data, metrics, ranks = evaluate(pack.model, ds, a.batch)
        file = a.output / a.model.stem / split / (name + ".npz")
        store(file, **data)
        record = dict(
            model=pack.info["sha256"],
            data=ds.sha256,
            sha256=digest(file),
            split=split,
            source=name,
            examples=len(data["row"]),
            clusters=len(np.unique(data["cluster"])),
            batch=a.batch,
            across=ev.GALLERY if name != "speech" else None,
            within=2 if name == "shear" else ev.WINS if name != "speech" else None,
            metrics=metrics,
            rank=ranks,
        )
        file.with_suffix(".json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        print(name, split, len(data["row"]), len(metrics), "measurements", flush=True)
        del ds


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--domains", nargs="+", choices=streams.ALL)
    p.add_argument("--split", choices=("dev", "test", "extra"), default="dev")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--output", type=Path, default=Path("results/multimodal/recall"))
    p.add_argument("--repacked", action="store_true")
    run(p.parse_args())
