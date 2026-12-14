"""Transfer WISDM phone training to unseen MotionSense recordings without adaptation."""

from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint

from . import audit, inertial_eval, streams
from .download import digest, fetch
from .inertial_data import NAMES
from .robot_data import ensure, store
from .train import setup

REVISION = "261cb0d60611a049ab38127738e42cc510ed50f4"
ZIP = "A_DeviceMotion_data.zip"
URL = f"https://raw.githubusercontent.com/mmalekzadeh/motion-sense/{REVISION}/data/{ZIP}"
SIZE = 73696396
SHA = "bc632abddbb1e92db31daa7b740710bc8f756f90febe385e6f1dc32ff8d92285"
# Indices into the unchanged WISDM phrase list. Collapse both directions of stairs.
ACTIVITY = {"wlk": 0, "jog": 1, "dws": 2, "ups": 2, "sit": 3, "std": 4}
COLS = [""] + [
    k + "." + axis
    for k in ("attitude", "gravity", "rotationRate", "userAcceleration")
    for axis in ("x", "y", "z")
]
COLS[1:4] = ["attitude.roll", "attitude.pitch", "attitude.yaw"]
HISTORY = 64
ORIGINS = 4
LOCK = audit.PAPER / "external.json"


def indices(n):
    """At tick k, use row floor(50*k/20). Never linearly interpolate into a future row."""
    return np.arange(((n - 1) * 2) // 5 + 1, dtype=np.int64) * 5 // 2


def convert(table):
    ensure(table.ndim == 2 and table.shape[1] == 10 and np.isfinite(table).all(), "Sensor table")
    ensure(np.array_equal(table[:, 0], np.arange(len(table))), "Interrupted source")
    observed = table[indices(len(table))]
    # Approximate Android accelerometer convention in SI units. Test the
    # alternative sign separately. No subject orientation is estimated.
    acc = -9.80665 * (observed[:, 1:4] + observed[:, 7:10])
    return np.column_stack((acc, observed[:, 4:7])).astype(np.float32)


def pack(root, output, download):
    path = root / ZIP
    fetch((URL, path, SIZE, SHA), not download)
    with ZipFile(path) as z:
        record = {}
        source_rows = 0
        for name in sorted(z.namelist()):
            matched = re.fullmatch(r"A_DeviceMotion_data/([a-z]+)_(\d+)/sub_(\d+)\.csv", name)
            if not matched:
                continue
            act, t, p = matched.groups()
            key = int(p), int(t), ACTIVITY[act]
            ensure(key not in record, "Duplicate trial")
            raw = io.BytesIO(z.read(name))
            ensure(raw.readline().decode().strip().split(",") == COLS, "Signal names")
            table = np.loadtxt(raw, delimiter=",", usecols=(0, 4, 5, 6, 7, 8, 9, 10, 11, 12))
            source_rows += len(table)
            x = convert(table)
            origins = np.linspace(
                HISTORY - 1, len(x) - 1 - max(streams.HORIZONS), ORIGINS, dtype=int
            )
            ensure(np.all(np.diff(origins) > 0), "Short recording")
            history = x[origins[:, None] + np.arange(1 - HISTORY, 1)]
            target = x[origins[:, None] + np.asarray(streams.HORIZONS)]
            record[key] = (origins, history, target)
    ensure(len(record) == 360 and source_rows == 1412865, "Unexpected coverage")
    keys = np.asarray(sorted(record), np.int16)
    people, counts = np.unique(keys[:, 0], return_counts=True)
    ensure(people.tolist() == list(range(1, 25)) and (counts == 15).all(), "Trial mapping")
    ensure(
        all(np.array_equal(np.bincount(keys[keys[:, 0] == p, 2]), [3, 2, 6, 2, 2]) for p in people),
        "Missing activity",
    )
    ticks, x, y = (np.concatenate(v) for v in zip(*(record[tuple(k)] for k in keys), strict=True))
    ids = np.repeat(keys, ORIGINS, axis=0)
    store(
        output,
        history=x,
        target=y,
        tick=ticks,
        participant=ids[:, 0],
        trial=ids[:, 1],
        label=ids[:, 2],
    )
    spec = dict(
        revision=REVISION,
        source=SHA,
        file=digest(output),
        trials=len(record),
        readings=source_rows,
        windows=len(x),
        subjects=len(people),
        labels=list(NAMES[:5]),
        origins=ORIGINS,
        calibration=audit.pack_hash("wisdm", "train"),
        controls=digest(audit.ROOT / "inertial" / "linear.npz"),
        selection=digest(Path(__file__)),
    )
    return spec


def controls(params, x, y):
    query, features = inertial_eval.design(x)
    pred = x[:, -1:] + inertial_eval.predict(params, query, "ar").reshape(y.shape)
    logits = inertial_eval.predict(params, features, "class")
    return dict(
        ar_error=np.square(pred - y).mean(-1),
        hold_error=np.square(x[:, -1:] - y).mean(-1),
        linear_5=logits[:, :5].argmax(1),
        linear_18=logits.argmax(1),
    )


def per_person(d, values):
    """Average windows within each activity for each participant first."""
    p = d["participant"]
    code = d["label"]
    return np.stack(
        [
            np.mean([values[(p == k) & (code == c)].mean(0, dtype=float) for c in range(5)], 0)
            for k in np.unique(p)
        ]
    )


def score(d):
    metrics = {}
    for k, x in d.items():
        if k.endswith(("_5", "_18")):
            metrics[k] = float(per_person(d, x == d["label"]).mean())
            metrics[k + "_by_class"] = [float((x[d["label"] == i] == i).mean()) for i in range(5)]
        if k.endswith("_error"):
            metrics[k] = np.sqrt(per_person(d, x).mean(0)).tolist()
    return metrics


@torch.inference_mode()
def forecast(pack, x, targets):
    model = pack.model
    phrases = model.target({"text": Signal.now(encode_text(NAMES))})
    requests = [("text", 0), *(("state", h) for h in streams.HORIZONS)]
    scores = []
    states = []
    for batch in torch.from_numpy(x).split(64):
        f = model({"state": Signal(batch)}, requests)
        scores.append(f.latent[:, 0] @ phrases.T)
        states.append(f.values[:, 1:, :6])
    logits = torch.cat(scores).numpy()
    z = torch.cat(states).numpy()
    return dict(
        model_5=logits[:, :5].argmax(1),
        model_18=logits.argmax(1),
        model_error=np.square(z - targets).mean(-1),
    )


def check():
    spec = audit.record(LOCK)
    ensure(
        spec["source"] == SHA
        and spec["selection"] == digest(Path(__file__))
        and spec["calibration"] == audit.pack_hash("wisdm", "train"),
        "External protocol changed",
    )
    return spec


def test(models, source, output):
    spec = check()
    ensure(digest(source) == spec["file"], "Unregistered external split")
    orig = audit.arrays(source)
    linear = audit.ROOT / "inertial" / "linear.npz"
    ensure(digest(linear) == spec["controls"], "Changed controls")
    params = audit.arrays(linear)
    setup(torch.device("cpu"), 0)
    for path in models:
        pack = load_checkpoint(path)
        ensure(pack.info["training"]["wisdm"] == spec["calibration"], "Use the phone training fit")
        norm = pack.calibration["wisdm"]
        data = {k: orig[k] for k in ("participant", "trial", "tick", "label")}
        for prefix, sign in (("", 1), ("flipped_", -1)):

            def scale(key):
                a = torch.from_numpy(orig[key].copy())
                a[:, :, :3] *= sign
                return norm.normalize("state", a).numpy()

            x, y = scale("history"), scale("target")
            rows = {**controls(params, x, y), **forecast(pack, x, y)}
            data.update({prefix + k: v for k, v in rows.items()})
        dest = output / (path.stem + ".npz")
        store(dest, **data)
        report = dict(
            model=pack.info["sha256"],
            sha256=digest(dest),
            data=spec["file"],
            protocol=digest(LOCK),
            metrics=score(data),
        )
        dest.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(
            path.stem,
            {k: v for k, v in report["metrics"].items() if not k.endswith("_by_class")},
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "check", "test"))
    p.add_argument("--root", type=Path, default=Path("sources") / "motionsense")
    p.add_argument("--source", type=Path, default=Path("scratch") / "motionsense" / "external.npz")
    p.add_argument("--output", type=Path, default=audit.ROOT / "external")
    p.add_argument("--download", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--models", nargs="+", type=Path)
    a = p.parse_args()
    if a.action == "prepare":
        spec = pack(a.root, a.source, a.download)
        if a.write:
            with LOCK.open("x") as f:
                f.write(json.dumps(spec, indent=2) + "\n")
        ensure(check() == spec, "Different external data")
        print(spec)
    elif a.action == "test":
        ensure(a.models and not a.write, "Select frozen models")
        test(a.models, a.source, a.output)
    else:
        print(check())
