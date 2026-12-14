"""Pin the timing readouts, inputs and analysis before evaluating unseen utterances."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiberjepa import modifier, steer, steering

from . import (
    modifier_agent,
    modifier_balance,
    modifier_data,
    modifier_fit,
    modifier_mlx,
    modifier_phrases,
    modifier_room,
    speech_world,
)
from .download import digest
from .robot_data import ensure

LOCK = modifier_data.LOCK
ROOT = modifier_data.ROOT
PRIMARY = "balanced"
CODE = (
    modifier,
    steer,
    steering,
    modifier_agent,
    modifier_balance,
    modifier_data,
    modifier_fit,
    modifier_mlx,
    modifier_phrases,
    modifier_room,
    speech_world,
)


def verify_inputs(split):
    root = ROOT / split
    meta = json.loads((root / "features.json").read_text())
    rows = modifier_data.rows_for(split)
    voices = modifier_data.voices_for(split)
    expected = len(rows) * len(voices)
    ensure(
        meta["split"] == split
        and meta["checkpoint"] == steering.CHECKPOINT
        and meta["voices"] == list(map(list, voices))
        and meta["phrases"] == list(map(list, rows))
        and len(set(meta["waveforms"])) == expected == len(meta["waveforms"]),
        "Wrong phrase set",
    )
    with np.load(root / "features.npz", allow_pickle=False) as f:
        ensure(
            f["text"].shape == (len(rows), 320)
            and f["audio"].shape == (len(voices), len(rows), 320)
            and np.array_equal(f["labels"], np.asarray([y for _, y in rows])),
            "Wrong observation dimensions",
        )
        ensure(
            meta["arrays"] == {k: modifier_data.data_sha(v) for k, v in f.items()}
            and all(np.isfinite(x).all() for x in f.values()),
            "Changed features",
        )
    return set(meta["waveforms"])


def read_predictions(split, name):
    vis = len(modifier_data.voices_for(split))
    n = len(modifier_data.rows_for(split))
    with np.load(ROOT / split / (name + ".npz"), allow_pickle=False) as record:
        z = record["logits"]
        ensure(z.shape == (vis + 1, n, 6) and np.isfinite(z).all(), "Invalid logits")
        check = modifier.codes(torch.from_numpy(z.reshape(-1, 6))).numpy().reshape(vis + 1, n)
        ensure(np.array_equal(check, record["codes"]), "Timing fields disagree with logits")
        return check


def agent_codes(split, name):
    doc = json.loads((ROOT / split / (name + ".json")).read_text())
    m = {"agent": modifier_agent, "mlx": modifier_mlx}[name]
    scores = np.asarray(doc["scores"], np.float64)
    ensure(
        doc["model"] == m.MODEL
        and doc["revision"] == m.REVISION
        and scores.shape == (len(modifier_data.rows_for(split)), 7)
        and np.isfinite(scores).all(),
        "Invalid agent outputs",
    )
    codes = np.array([steering.Edit.from_dict(v).code for v in doc["edits"]])
    ensure(np.array_equal(codes, scores.argmax(-1)), "Agent changed tool output")
    return codes


def verify_development():
    waveforms = set()
    for part in ("train", "balance", "dev"):
        row = verify_inputs(part)
        ensure(not row & waveforms, "Training and development recordings overlap")
        waveforms.update(row)
    identities = {}
    y = np.array([v for _, v in modifier_data.rows_for("dev")])
    best = {}
    for name, (_, variant) in modifier_fit.RECIPES.items():
        path = modifier_fit.WEIGHTS / (name + ".pt")
        archive = torch.load(path, map_location="cpu", weights_only=True)
        seed = modifier_fit.CONTROLS.get(name, ("both", modifier_fit.SEED))[1]
        ensure(archive["variant"] == variant and archive["seed"] == seed, "Variant or seed changed")
        identities[name] = digest(path)
        modifier.Readout.restore(path, sha256=identities[name])
        with np.load(ROOT / "train" / (name + ".npz"), allow_pickle=False) as f:
            x = f["trace"]
            ensure(
                x.shape == (modifier_fit.STEPS, 3) and np.isfinite(x).all() and (x >= 0).all(),
                "Invalid optimizer trace",
            )
        pred = read_predictions("dev", name)
        if not name.startswith("balanced_"):
            best[name] = int((pred[1:] == y).sum())
    ensure(
        identities[PRIMARY] == steer.READOUT and best[PRIMARY] == 47 == max(best.values()),
        "Selection changed",
    )
    for agent in ("agent", "mlx"):
        agent_codes("dev", agent)
    return identities, best


def make():
    ensure(digest(modifier_data.WEIGHTS) == steering.CHECKPOINT, "Unexpected encoder")
    identities, best = verify_development()
    source = {Path(m.__file__).name: digest(m.__file__) for m in CODE}
    large = Path("experiments/multimodal")
    for module in ("modifier_lock", "modifier_report"):
        f = large / (module + ".py")
        source[f.name] = digest(f)
    files = [
        f
        for part in ("train", "balance", "dev")
        for f in (ROOT / part).glob("*")
        if f.suffix in (".json", ".npz")
    ]
    return dict(
        primary=PRIMARY,
        dev_speech=best,
        weights=identities,
        checkpoint=steering.CHECKPOINT,
        code=source,
        receipts={str(f): digest(f) for f in sorted(files)},
        test_phrases=len(modifier_data.rows_for("test")),
        test_voices=len(modifier_data.voices_for("test")),
        test_groups=modifier_room.COUNT["test"],
    )


def run(write=False):
    expected = make()
    if write:
        ensure(not LOCK.exists() and not (ROOT / "test").exists(), "Test already started")
        LOCK.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n")
    ensure(json.loads(LOCK.read_text()) == expected, "Inputs, procedure or weights have changed")
    return expected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    print(run(p.parse_args().write)["dev_speech"])
