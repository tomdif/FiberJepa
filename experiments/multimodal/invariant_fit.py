"""Calibrate the same two decoder outputs using grouped training moments only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint
from fiber.multimodal.signals import Memory

from . import compass, interchange, mswc_data, plane_fit, streams
from . import harmonic_fit as hf
from .download import digest
from .robot_data import ensure, store
from .train import setup

ROOT = hf.ROOT.parent / "invariant"
LOCK = Path("benchmarks/multimodal/frozen/invariant.json")
SAMPLES = 4096
SEED = 219608
MODES = ("base", "paired", "shift", "other", "direct")


def sample(ds):
    ensure(
        ds.sha256
        == json.loads((streams.DATA / "speech" / "index.json").read_text())["train"]["sha256"],
        "Only training clips",
    )
    tag = ds.classes[ds.data["label"].long()].cpu().numpy()
    labels = np.array([ds.labels.index(w) for w in compass.WORDS])
    g = np.random.default_rng(SEED)
    ids = np.stack(
        [g.choice(np.flatnonzero(tag == i), SAMPLES // 4, replace=False) for i in labels], axis=1
    ).reshape(-1)
    other = g.choice(np.flatnonzero(~np.isin(tag, labels)), SAMPLES, replace=False)
    ensure(np.unique(np.r_[ids, other]).size == 2 * SAMPLES, "Duplicate recording")
    scenes = np.tile(np.arange(128).repeat(4), SAMPLES // 512)
    np.testing.assert_array_equal(tag[ids], np.tile(labels, SAMPLES // 4))
    return dict(voice=ids, other=other, scene=scenes, typed=tag[other])


def index(memory, indices):
    return Memory(*(x.index_select(0, indices) for x in memory))


def differences(x, y):
    diff = x.astype(float) - y
    return diff.T @ diff / len(x)


def moments(x, y):
    return dict(avg=x.mean(0), label=y.mean(0), second=x.T @ x / len(x), cross=x.T @ y / len(x))


def solve(states, d):
    x = states.astype(float).reshape(-1, states.shape[-1])
    y = np.tile(hf.anchors().astype(float), (len(states), 1))
    m = moments(x, y)
    regularizer = hf.PENALTY * np.trace(m["second"] - np.outer(m["avg"], m["avg"])) / x.shape[1]
    ensure(regularizer > 0, "No variation")
    weights, biases = [], []
    for method in MODES:
        direct = method == "direct"
        mu = (m["avg"] + d["avg"]) * 0.5 if direct else m["avg"]
        target = (m["label"] + d["label"]) * 0.5 if direct else m["label"]
        xx = m["second"].copy()
        xy = m["cross"].copy()
        if direct:
            xx += d["second"]
            xy += d["cross"]
        elif method != "base":
            xx += d["delta_" + method]
        xx -= (1 + int(direct)) * np.outer(mu, mu)
        xy -= (1 + int(direct)) * np.outer(mu, target)
        a = np.linalg.solve(xx + regularizer * np.eye(len(xx)), xy)
        weights.append(a)
        biases.append(target - mu @ a)
    return np.stack(weights), np.stack(biases)


@torch.inference_mode()
def train(name, ds, rows):
    device = ds.device
    pack = load_checkpoint(Path("models/multimodal") / (name + ".pt"), device=device)
    model = pack.model
    with np.load(plane_fit.DEV, allow_pickle=False) as data:
        rgb = torch.tensor(data["images"], device=device).flatten(0, 1)
        x = torch.tensor(data["state"], device=device).repeat_interleave(2, 0)
    env, _ = hf.scene_for(pack, rgb, x)
    keys = model.target({"text": Signal.now(encode_text(ds.labels, device=device))})

    def predict(ids, sentence=None):
        chunks = []
        for j in range(0, SAMPLES, 128):
            sl = slice(j, j + 128)
            scene = index(env, torch.tensor(rows["scene"][sl], device=device))
            if sentence is None:
                clips = ds.data["audio"][torch.tensor(ids[sl], device=device)]
                cue = model.predict(
                    model.observe({"audio": Signal.now(clips)}), [("text", 0)]
                ).latent[:, 0]
            else:
                cue = keys[torch.tensor(sentence[sl], device=device)]
            h, _ = interchange.predictions(model, scene, cue)
            chunks.append(h.double().cpu().numpy())
        return np.concatenate(chunks)

    speech = predict(rows["voice"])
    labels = np.tile([ds.labels.index(k) for k in compass.WORDS], SAMPLES // 4)
    typed = predict(None, labels)
    shifted = np.roll(typed.reshape(-1, 4, typed.shape[-1]), 1, axis=1).reshape(typed.shape)
    other = predict(rows["other"])
    other_t = predict(None, rows["typed"])
    y = np.tile(hf.hw.room.AXES.astype(float), (SAMPLES // 4, 1))
    d = dict(
        **moments(speech, y),
        delta_paired=differences(speech, typed),
        delta_shift=differences(speech, shifted),
        delta_other=differences(other, other_t),
    )
    with np.load(hf.ROOT / "axes" / (name + ".npz"), allow_pickle=False) as a:
        weight, bias = solve(a["states"], d)
        np.testing.assert_allclose(weight[0], a["weight"][:, :2], rtol=0, atol=1e-8)
        np.testing.assert_allclose(bias[0], a["bias"][:2], rtol=0, atol=1e-8)
        np.testing.assert_allclose(
            typed.reshape(-1, 128, 4, 192).mean(0), a["states"][:, :4], rtol=0, atol=3e-4
        )
    path = ROOT / "fit" / (name + ".npz")
    store(path, **d, **rows, weight=weight, bias=bias)
    meta = dict(
        code=digest(__file__),
        file=digest(path),
        model=pack.info["sha256"],
        speech=ds.sha256,
        parent=digest(hf.LOCK),
        modes=MODES,
        torch=str(torch.__version__),
    )
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(name, digest(path), flush=True)


def verify(write=False):
    hf.verify()
    files = {}
    ref = None
    src = json.loads((streams.DATA / "speech" / "index.json").read_text())["train"]
    for name in compass.NAMES:
        path = ROOT / "fit" / (name + ".npz")
        meta = json.loads(path.with_suffix(".json").read_text())
        ensure(
            meta["file"] == digest(path)
            and meta["model"] == digest(Path("models/multimodal") / (name + ".pt"))
            and meta["code"] == digest(__file__)
            and meta["parent"] == digest(hf.LOCK)
            and meta["speech"] == src["sha256"]
            and tuple(meta["modes"]) == MODES,
            "Changed training",
        )
        with (
            np.load(hf.ROOT / "axes" / (name + ".npz"), allow_pickle=False) as a,
            np.load(path, allow_pickle=False) as d,
        ):
            snapshots = np.stack([d[k] for k in ("scene", "voice", "other", "typed")])
            if ref is None:
                ref = snapshots
            np.testing.assert_array_equal(snapshots, ref)
            ids = snapshots[1:3]
            ensure(
                ids.shape == (2, SAMPLES)
                and ids.min() >= 0
                and ids.max() < src["utterances"]
                and np.unique(ids).size == 2 * SAMPLES,
                "Invalid training indices",
            )
            np.testing.assert_array_equal(
                d["scene"], np.tile(np.arange(128).repeat(4), SAMPLES // 512)
            )
            weight, bias = solve(a["states"], d)
            np.testing.assert_allclose(weight, d["weight"], atol=1e-8, rtol=0)
            np.testing.assert_allclose(bias, d["bias"], atol=1e-8, rtol=0)
            np.testing.assert_allclose(weight[0], a["weight"][:, :2], atol=1e-8, rtol=0)
            np.testing.assert_allclose(bias[0], a["bias"][:2], atol=1e-8, rtol=0)
        files[name] = digest(path)
    index = json.loads(mswc_data.INDEX.read_text())
    ensure(
        index["source"] == digest(mswc_data.source.PIN)
        and index["code"] == digest(mswc_data.__file__),
        "Bad source",
    )
    record = dict(
        weights=files,
        parent=digest(hf.LOCK),
        code=digest(__file__),
        test=digest(Path(__file__).with_name("invariant_eval.py")),
        external=digest(mswc_data.INDEX),
    )
    if write:
        ensure(not LOCK.exists() and not (ROOT / "out").exists(), "Already evaluated")
        LOCK.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    ensure(json.loads(LOCK.read_text()) == record, "Wrong inputs or model")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--fit", action="store_true")
    group.add_argument("--write", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.fit:
        hf.verify()
        device = torch.device(a.device)
        setup(device, 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        speech = streams.load("speech", "train", device=device)
        rows = sample(speech)
        for name in compass.NAMES:
            train(name, speech, rows)
    else:
        verify(a.write)
