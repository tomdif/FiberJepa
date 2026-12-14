"""Evaluate frozen models on disjoint clips, episodes, instructions or surfaces.

Store per-example errors, ranks and intervention outcomes. No source images,
speech samples, hidden simulator state or unredacted recordings are exported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint

from . import streams
from .download import digest
from .objective import semantic
from .robot_data import ensure, store
from .train import setup

VIEWS = ("rgb", "wrist")
SETS = {"new_tasks": "libero", "new_surface": "shear", "novel_contact": "cria", "watch": "wisdm"}
SELECTION = 431955
WINS = 4
GALLERY = 32


def choose(ds):
    """Up to four windows per episode, one per round. Keep paired interventions adjacent."""
    rows = ds.rows.cpu().numpy()
    if "episode" not in ds.data or ds.name == "shear":
        return rows
    episode = ds.data["episode"].cpu().numpy()[rows]
    groups = np.split(rows, np.nonzero(np.diff(episode))[0] + 1)
    rng = np.random.default_rng(SELECTION + streams.ALL.index(ds.name))
    draws = [rng.choice(g, size=min(WINS, len(g)), replace=False) for g in groups]
    return np.array(
        [
            draws[j][i]
            for i in range(WINS)
            for j in rng.permutation(len(groups))
            if i < len(draws[j])
        ]
    )


def gallery(episodes, n=GALLERY):
    """Positive first, followed by different-episode negatives sampled without replacement."""
    ensure(len(set(episodes.tolist())) >= n, "Too few independent episodes")
    rng = np.random.default_rng(SELECTION)
    out = np.empty((len(episodes), n), np.int64)
    for i, e in enumerate(episodes):
        used = {e}
        out[i, 0] = i
        while len(used) < n:
            for j in rng.integers(len(episodes), size=n * 2):
                if episodes[j] not in used:
                    out[i, len(used)] = j
                    used.add(episodes[j])
                    if len(used) == n:
                        break
    return out


def ranks(prediction, target, ids):
    z = torch.from_numpy(prediction)
    k = torch.from_numpy(target)
    outcome = []
    for i in range(0, len(z), 512):
        q = z[i : i + 512]
        sim = (q[:, None] * k[ids[i : i + 512]]).sum(-1)
        positive = sim[:, :1]
        first = (sim.max(-1).values == positive[:, 0]).float() / (sim == positive).sum(-1)
        outcome.append(first)
    return torch.cat(outcome).numpy()


def cpu(x):
    return x.detach().float().cpu().numpy()


def value_metrics(pred, w, tag, ds, buf):
    n = len(streams.HORIZONS)
    std = ds.stats["state"][1]
    for j, name in enumerate(("state", "touch")):
        if name not in w.future:
            continue
        y = w.future[name].float()
        q = pred.values[:, n * j : n * (j + 1), : y.size(-1)]
        error = q - y
        buf[f"{tag}_{name}"] = cpu(error.square().mean(-1))
        if ds.name == "shear" and name == "state":
            buf[f"{tag}_cart"] = cpu(error[:, -1, 2] * std[2] * 1000)
            # Use the predicted coordinate directly. Adding a rounded residual
            # to a different target can create a false ordering between ties.
            buf[f"{tag}_position"] = cpu(q[:, -1, 2])
            if tag == "all":
                buf["cart_truth"] = cpu(y[:, -1, 2] * std[2] * 1000)
        if ds.name in ("droid", "soundact", "cria") and name == "state":
            native = error[:, -1, :3] * error.new_tensor(std[:3]) * 100
            buf[f"{tag}_cm"] = cpu(native.norm(dim=1))


def simple(w, ds, buf):
    n = len(streams.HORIZONS)
    for name in ("state", "touch"):
        if name not in w.future:
            continue
        y = w.future[name]
        now = w.history[name].values[:, -1:]
        hold = now - y
        slope = (now - w.history[name].values[:, :1]) / (w.history[name].values.shape[1] - 1)
        drift = hold + slope * ds.future[None, :, None]
        buf["persist_" + name] = cpu(hold.square().mean(-1))
        buf["linear_" + name] = cpu(drift.square().mean(-1))
        buf["mean_" + name] = cpu(y.square().mean(-1))
        if ds.name in ("droid", "soundact", "cria") and name == "state":
            for tag, err in (("persist", hold), ("linear", drift)):
                native = err[:, n - 1, :3] * err.new_tensor(ds.stats["state"][1][:3]) * 100
                buf[tag + "_cm"] = cpu(native.norm(dim=-1))
        if ds.name == "shear" and name == "state":
            buf["persist_cart"] = cpu(hold[:, -1, 2] * ds.stats["state"][1][2] * 1000)
            buf["persist_position"] = cpu(now[:, -1, 2])


def classify(z, words, y, output, prefix=""):
    scores = z @ words.T
    order = scores.argsort(-1, descending=True)
    output[prefix + "prediction"] = order[:, 0].cpu().numpy().astype(np.int32)
    output[prefix + "rank"] = (
        (1 + (order == y[:, None]).long().argmax(-1)).cpu().numpy().astype(np.int32)
    )


def only(history, keep):
    return {k: v for k, v in history.items() if k in keep}


def robot(model, ds, w, words, complete, other_plan, other_state):
    out = {}
    simple(w, ds, out)
    asks = [(k, h) for k in ("state", "touch") if k in w.future for h in streams.HORIZONS]
    has_rgb = "rgb" in w.history
    if has_rgb:
        asks.append(("rgb", streams.WINDOW))
    if w.label is not None:
        asks.append(("text", 0))
    mem = model.observe(w.history, check=False)

    def run(tag, scene, plan, aggregate=False):
        pred = model.predict(scene, asks, plan, check=False, aggregate_only=aggregate)
        value_metrics(pred, w, tag, ds, out)
        if tag in ("all", "vision", "sensors", "shuffled"):
            out["z_" + tag + "_state"] = cpu(pred.latent[:, len(streams.HORIZONS) - 1])
            if has_rgb:
                out["z_" + tag + "_rgb"] = cpu(pred.latent[:, asks.index(("rgb", streams.WINDOW))])
        return pred

    full = run("all", mem, w.plan)
    if w.plan is not None:
        run("passive", mem, None)
        run("net", mem, w.plan, True)
        run("shuffled", mem, other_plan)
    if "audio" in w.history:
        silent = model.observe(only(w.history, set(w.history) - {"audio"}), check=False)
        run("silent", silent, w.plan)
    if "touch" in w.history:
        missing = model.observe(only(w.history, set(w.history) - {"touch"}), check=False)
        run("blindforce", missing, w.plan)
    if has_rgb:
        picture = model.observe(only(w.history, VIEWS), check=False)
        vision = run("vision", picture, w.plan)
        sensors = model.observe(only(w.history, set(w.history) - set(VIEWS)), check=False)
        run("sensors", sensors, w.plan)
        if "wrist" in w.history:
            m = model.observe(only(w.history, set(w.history) - {"wrist"}), check=False)
            run("single", m, w.plan)
        if w.label is not None:
            out["label"] = w.label.cpu().numpy().astype(np.int32)
            classify(full.latent[:, -1], words, w.label, out)
            classify(vision.latent[:, -1], words, w.label, out, "camera_")
            if complete is not None:
                classify(full.latent[:, -1], complete, ds.classes[w.label], out, "open_")
    elif w.label is not None:
        out["label"] = w.label.cpu().numpy().astype(np.int32)
        classify(full.latent[:, -1], words, w.label, out)
        for k, sl in (("acceleration", slice(0, 3)), ("rotation", slice(3, 6))):
            x = w.history["state"].values
            mask = torch.zeros_like(x, dtype=torch.bool)
            mask[:, :, sl] = True
            reduced = model.observe({"state": Signal(x, channels=mask)}, check=False)
            prediction = run(k, reduced, None)
            classify(prediction.latent[:, -1], words, w.label, out, k + "_")
    for name in ("state", "rgb"):
        if name not in w.future:
            continue
        truth = w.future[name]
        if name == "state":
            truth = truth[:, -1]
        key = model.target({name: Signal.now(truth)}, check=False)
        out["z_target_" + name] = cpu(key)
        base = model.target({name: Signal.now(w.history[name].values[:, -1])}, check=False)
        out["z_current_" + name] = cpu(base)
        if name == "state" and w.plan is not None:
            commands = [("action", h) for h in streams.HORIZONS]
            demo = torch.stack([w.plan[:, :h].mean(1) for h in streams.HORIZONS], 1)
            choices = {"none": None}
            if w.label is None:
                choices["goal"] = key
                choices["wrong"] = model.target({"state": Signal.now(other_state)}, check=False)
            else:
                choices["words"] = words.index_select(0, w.label)
                choices["wrong"] = words.index_select(0, (w.label + 1) % len(words))
            out["inverse_zero"] = cpu(demo.square().mean(-1))
            for key_name, cue in choices.items():
                pred = model.predict(mem, commands, cue=cue, check=False)
                out["inverse_" + key_name] = cpu(
                    (demo - pred.values[..., : demo.shape[-1]]).square().mean(-1)
                )
    return out


def effective_rank(z):
    x = torch.from_numpy(z).double()
    spectrum = torch.linalg.svdvals(x - x.mean(0)).square()
    p = spectrum / spectrum.sum().clamp_min(1e-15)
    return float(torch.exp(-(p * p.clamp_min(1e-15).log()).sum()))


def speech(model, ds, w, words):
    mem = model.observe(w.history, check=False)
    text = model.predict(mem, [("text", 0)], check=False).latent[:, 0]
    result = dict(label=w.label.cpu().numpy().astype(np.int32), z_label=cpu(text))
    classify(text, words, w.label, result)
    classify(model.encoder.embed(mem), words, w.label, result, "direct_")
    return result


def public_metrics(d):
    r = {}
    for key in sorted(d):
        if key.endswith("_state") or key.endswith("_touch") or key.startswith("inverse_"):
            r[key] = np.sqrt(d[key].astype(float).mean(0)).tolist()
        if key.startswith("get_") or key.endswith("_cm"):
            r[key] = float(d[key].mean(dtype=np.float64))
        if key.endswith("_cart"):
            err = d[key].astype(np.float64)
            truth = d["cart_truth"].astype(np.float64)
            score = d[key.removesuffix("_cart") + "_position"].astype(np.float64).reshape(-1, 2)
            diff = np.diff(truth.reshape(-1, 2), axis=1).ravel()
            product = (score[:, 1] - score[:, 0]) * diff
            r[key] = float(np.sqrt(np.mean(err**2)))
            r[key + "_order"] = float(((product > 0) + 0.5 * (product == 0)).mean())
        if key == "rank" or key.endswith("_rank"):
            r[key + "_top1"] = float((d[key] == 1).mean())
            r[key + "_top5"] = float((d[key] <= 5).mean())
    if "label" in d:
        r["macro"] = float(
            np.mean([(d["rank"][d["label"] == i] == 1).mean() for i in np.unique(d["label"])])
        )
    return r


@torch.inference_mode()
def evaluate(model, ds, batch):
    selected = choose(ds)
    label = semantic(model, ds) if ds.tokens is not None else None
    complete = None
    if ds.name == "libero":
        complete = model.target({"text": Signal.now(encode_text(ds.labels, device=ds.device))})
    keys = torch.as_tensor(selected, device=ds.device)
    chunks = []
    is_speech = "audio" in ds.data and "state" not in ds.data
    group = "speaker" if is_speech else "episode"
    ids = ds.data[group].index_select(0, keys).cpu().numpy()
    cluster = ids // 2 if ds.name == "shear" else ids
    if not is_speech:
        # Cyclic shift in a cluster-sorted order gives a derangement even if
        # the same episode supplies several windows.
        order = np.argsort(cluster, kind="stable")
        swapped = np.empty_like(order)
        swapped[order] = np.roll(order, len(keys) // 3)
        ensure((cluster[swapped] != cluster).all(), "Plan mismatch crossed into its own episode")
        altered = keys[torch.as_tensor(swapped, device=ds.device)]
    for start in range(0, len(keys), batch):
        ix = keys[start : start + batch]
        w = ds.window(ix)
        if is_speech:
            r = speech(model, ds, w, label)
        else:
            alt = other_state = None
            if w.plan is not None:
                alt = streams.take(ds.data["action"], altered[start : start + len(ix)], ds.command)
                other_state = ds.data["state"].index_select(
                    0, altered[start : start + len(ix)] + streams.WINDOW
                )
            r = robot(model, ds, w, label, complete, alt, other_state)
        chunks.append(r)
    data = {k: np.concatenate([item[k] for item in chunks]) for k in chunks[0]}
    data["cluster"] = cluster
    data["row"] = selected
    diag = {}
    if not is_speech:
        lookup = gallery(data["cluster"])
        for k, z in list(data.items()):
            if not k.startswith("z_") or k.startswith("z_target_"):
                continue
            target = k.rsplit("_", 1)[-1]
            data["get_" + k[2:]] = ranks(z, data["z_target_" + target], lookup)
    for k in list(data):
        if k.startswith("z_"):
            diag[k] = effective_rank(data.pop(k))
    return data, diag


def run(a):
    device = torch.device(a.device)
    setup(device, 0)
    bundle = load_checkpoint(a.model, device=device)
    names = a.domains or [name for name in bundle.calibration if name in streams.ALL]
    if a.split == "extra":
        names = [n for n in SETS.values() if n in bundle.calibration]
    for name in names:
        split = a.split if a.split != "extra" else next(k for k, v in SETS.items() if v == name)
        ds = streams.load(
            name,
            split,
            root=a.root,
            device=device,
            stats=bundle.calibration[name].stats,
            verify=not a.repacked,
        )
        values, rank = evaluate(bundle.model, ds, a.batch)
        folder = a.output / a.model.stem / split
        path = folder / (name + ".npz")
        store(path, **values)
        metrics = public_metrics(values)
        record = dict(
            model=bundle.info["sha256"],
            data=ds.sha256,
            sha256=digest(path),
            source=name,
            split=split,
            examples=len(values["row"]),
            batch=a.batch,
            clusters=len(np.unique(values["cluster"])),
            rank=rank,
            metrics=metrics,
        )
        (folder / (name + ".json")).write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        print(
            name,
            split,
            record["examples"],
            " ".join(
                f"{k}={v[-1] if isinstance(v, list) else v:.4f}"
                for k, v in metrics.items()
                if k
                in (
                    "all_state",
                    "persist_state",
                    "sensors_state",
                    "vision_state",
                    "shuffled_state",
                    "all_cart",
                    "all_cart_order",
                    "all_cm",
                    "persist_cm",
                    "rank_top1",
                    "get_all_rgb",
                )
            ),
            flush=True,
        )
        del ds


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--output", type=Path, default=Path("results/multimodal/eval"))
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--domains", nargs="+", choices=streams.ALL)
    p.add_argument("--split", choices=("dev", "test", "extra"), default="dev")
    p.add_argument("--repacked", action="store_true")
    run(p.parse_args())
