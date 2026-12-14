"""Generate eight continuous movements from a recorded word and a demonstration.

The decoder never sees a true start, endpoint, target, label or list of plans.
Written words and true axes are only used by the explicitly marked controls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import encode_text, load_checkpoint
from fiberjepa.tangent import homogeneous

from . import compose_world as world
from . import goal_plans
from . import mswc_data as corpus
from . import transverse_train as train
from .download import digest
from .robot_data import ensure, store
from .speech_world import AXES

data = train.data
ROOT = world.ROOT
LOCK = Path("benchmarks/multimodal/frozen/composition.json")
OUT = ROOT / "out"
MODES = ("full", "direct", "plain", "no_base", "raw")
EXTRA = (
    "voice_only",
    "image_only",
    "wrong_voice",
    "wrong_image",
    "text",
    "motor",
    "given_axis",
    "known_demo",
    "nearest",
    "separate",
    "exact",
)
METHODS = (*MODES, *EXTRA)
PRIMARY = ("direct", "plain", "separate", "nearest", "wrong_voice", "wrong_image")
B = world.SIZE
NORMAL = world.SHIFTS[0]


def files(name):
    return [
        data.MODELS / f"{name}.pt",
        train.raw.MODELS / f"{name}_raw.npz",
        train.raw.ROOT / "train" / f"{name}_raw.json",
        *[train.MODELS / f"{name}_{k}.pt" for k in MODES if k != "raw"],
    ]


def seal(write=False):
    world.read()
    from . import speech_world

    entries = [
        __file__,
        world.__file__,
        corpus.__file__,
        speech_world.__file__,
        train.__file__,
        train.raw.__file__,
        train.raw.moment_data.__file__,
        train.op.__file__,
        train.raw.op.__file__,
        goal_plans.__file__,
        data.__file__,
        world.BANK,
        world.BANK.with_suffix(".json"),
        corpus.INDEX,
        *(f for n in data.NAMES for f in files(n)),
    ]
    stamp = {str(Path(q).absolute().relative_to(Path.cwd())): digest(q) for q in entries}
    meta = dict(
        hashes=stamp,
        inputs=json.loads(corpus.INDEX.read_text())["pack"],
        methods=list(METHODS),
        reference="full",
        comparisons=list(PRIMARY),
        shift=list(world.SHIFTS),
        minimum=world.TOLERANCE,
    )
    if write:
        ensure(not LOCK.exists() and not OUT.exists(), "Already started")
        LOCK.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    ensure(json.loads(LOCK.read_text()) == meta, "Changed composition study")
    return digest(LOCK)


def recordings(w):
    ensure(json.loads(corpus.INDEX.read_text())["pack"] == digest(corpus.DEST), "Bad corpus")
    with np.load(corpus.DEST, allow_pickle=False) as f:
        ix = w["permutation"]
        clip, word, group = (f[k][ix] for k in ("audio", "label", "group"))
    np.testing.assert_array_equal(np.bincount(word), corpus.EXPECTED)
    ensure(tuple(data.WORDS) == corpus.WORDS and len(clip) == B, "Vocabulary mismatch")
    return clip, word, np.unique(group, return_inverse=True)[1].astype(np.int32)


def features(net, k, d, device):
    full = torch.from_numpy(train.raw.moment_data.encode(net, k, d, device)[0])
    simple = train.raw.measure(k, d, device).cpu()
    return torch.cat((full, simple), 1)


def readouts(name):
    coef = train.raw.load(name, "raw")[-10:]

    def raw(x):
        return (homogeneous(x[..., -9:]).double() @ coef).float()

    return {k: raw if k == "raw" else train.load(name, k) for k in MODES}


def add(picture, spoken):
    request = picture + world.OFFSET * spoken
    mag = np.linalg.norm(request, axis=-1, keepdims=True)
    return np.asarray(request / np.maximum(1, mag / world.MAX_SPEED), dtype=np.float32)


def nearest(v):
    return AXES[(v @ AXES.T).argmax(1)]


def arms(d, commands, word, shift=NORMAL):
    """Rebuild every action using the saved two-number observations."""
    v = d["voice_full"]
    image = d["image_" + shift + "_full"]
    ans = {k: add(d["image_" + shift + "_" + k], d["voice_" + k]) for k in MODES}
    if shift == NORMAL:
        axis = AXES[word % 4]
        demo = commands.mean(1)
        ans.update(
            voice_only=add(0, v),
            image_only=add(image, 0),
            wrong_voice=add(image, np.roll(v, 1, axis=0)),
            wrong_image=add(np.roll(image, 1, axis=0), v),
            text=add(image, d["named"][word]),
            motor=add(d["motion"], v),
            given_axis=add(image, axis),
            known_demo=add(demo, v),
            nearest=add(image, nearest(v)),
            separate=add(d["image_original_raw"], v),
            exact=add(demo, axis),
        )
    return ans


def check(d, w):
    np.testing.assert_array_equal(np.bincount(d["word"]), corpus.EXPECTED)
    spec = json.loads(corpus.INDEX.read_text())
    ensure(len(np.unique(d["subject"])) == spec["groups"], "Speaker count")
    for shift in world.SHIFTS:
        z = arms(d, w["commands"], d["word"], shift)
        keys = METHODS if shift == NORMAL else MODES
        a = d[shift]
        ensure(
            np.isfinite(a).all()
            and a.shape == (len(keys), B, 2)
            and np.linalg.norm(a, axis=-1).max() < world.MAX_SPEED + 1e-6,
            "Unbounded program",
        )
        np.testing.assert_allclose(a, np.stack([z[k] for k in keys]), atol=2e-6, rtol=0)


@torch.inference_mode()
def generate(name, device, w, clip, word, subject):
    model = load_checkpoint(data.MODELS / (name + ".pt"), device=device).model
    lookup = readouts(name)
    voice = features(model, "audio", clip, device)
    d = {"voice_" + k: net(voice).numpy() for k, net in lookup.items()}
    for shift in world.SHIFTS:
        pair = world.transform(w["images"], shift)
        x = features(model, "rgb", pair.reshape(-1, 64, 64, 3), device).unflatten(0, (B, 2))
        for k, net in lookup.items():
            obs = net(x).numpy()
            d["image_" + shift + "_" + k] = obs[:, 1] - obs[:, 0]
    d["motion"] = lookup["full"](features(model, "action", w["commands"], device)).numpy()
    d["named"] = lookup["full"](
        features(model, "text", encode_text(data.WORDS, device=device), device)
    ).numpy()
    d.update(word=word, subject=subject)
    for shift in world.SHIFTS:
        z = arms(d, w["commands"], word, shift)
        d[shift] = np.stack(list(z.values()))
    check(d, w)
    dest = OUT / (name + ".npz")
    store(dest, **d)
    record = dict(commit=digest(LOCK), output=digest(dest))
    dest.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print(name, record, flush=True)


def load(name, w):
    p = OUT / (name + ".npz")
    ensure(
        json.loads(p.with_suffix(".json").read_text())
        == dict(commit=digest(LOCK), output=digest(p)),
        "Bad observations",
    )
    with np.load(p, allow_pickle=False) as f:
        d = dict(f)
    check(d, w)
    return d


def run(dev):
    data.precise(dev)
    w = world.read()
    inputs = recordings(w)
    for name in data.NAMES:
        generate(name, dev, w, *inputs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--eval", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    print("Lock", seal(args.write))
    if args.eval:
        run(torch.device(args.device))
