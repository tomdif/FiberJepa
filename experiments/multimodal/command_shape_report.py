"""Verify physical replay features and tabulate the two command-geometry panels."""

from __future__ import annotations

import argparse
import json

import numpy as np

from fiberjepa.steering import CHECKPOINT

from . import command_geometry as cm
from . import command_motion as motion
from . import command_transport as tr
from . import modifier_norm as norm
from . import modifier_norm_report as inputs
from . import tables
from .download import digest
from .robot_data import ensure

DEST = tables.FOLDER / "geometry"
PAIRS = (
    ("text", "speech"),
    ("speech", "text"),
    ("speech", "state"),
    ("text", "state"),
    ("state", "text"),
    ("state", "speech"),
    ("text", "action"),
    ("speech", "action"),
    ("action", "state"),
    ("state", "action"),
)
SLICES = dict(key=slice(192, None), memory=slice(192))


def physical(split):
    f = motion.ROOT / (split + ".npz")
    meta = json.loads(f.with_suffix(".json").read_text())
    n = 128 if split == "test" else 32
    ensure(
        meta["model"] == CHECKPOINT
        and digest(f) == meta["file"]
        and meta["split"] == split
        and meta["inputs"] == digest(motion.SOURCE / split / "rooms.npz"),
        "Changed replay",
    )
    with np.load(f, allow_pickle=False) as raw:
        ensure(
            set(raw) == {"action", "state", "state_arc", "action_arc"}
            and all(v.shape == (n, 2, 2, 6, 320) and np.isfinite(v).all() for v in raw.values()),
            "Incomplete motion sensor data",
        )
        x = cm.motion(raw)
    return x


def nuisance(feat, meta, report):
    values = dict(
        characters=[len(t) for t, _ in meta["phrases"]],
        words=[len(t.split()) for t, _ in meta["phrases"]],
    )
    if "samples" in meta:
        values["samples"] = np.asarray(meta["samples"]).reshape(4, -1).mean(0)
    y = feat["labels"]
    idx = np.stack([np.flatnonzero(y == i) for i in range(6)], 1)

    def against(v):
        x = np.asarray(v, np.float64)[idx][..., None]
        d = cm.distances(x)
        return dict(
            group_means=x[..., 0].mean(0).tolist(),
            distances=d.tolist(),
            **{k: cm.compare(report[k]["distances"], d) for k in ("text", "speech")},
        )

    return {k: against(v) for k, v in values.items()}


def residual_length(feat, meta, sl):
    """Descriptive, pooled adjustment for length before grouping into classes."""
    x = cm.language(feat)
    idx = np.stack([np.flatnonzero(feat["labels"] == i) for i in range(6)], 1)
    n = idx.size
    y = np.ones((n, 4))
    y[:, 1] = np.array([len(t) for t, _ in meta["phrases"]])[idx].ravel()
    y[:, 2] = np.array([len(t.split()) for t, _ in meta["phrases"]])[idx].ravel()
    y[:, 3] = np.asarray(meta["samples"]).reshape(4, -1).mean(0)[idx].ravel()
    z = {}
    for k, t in x.items():
        v = t[..., sl].astype(float).reshape(n, -1)
        residual = v - y @ np.linalg.lstsq(y, v, rcond=None)[0]
        z[k] = residual.reshape(*idx.shape, -1)
    return dict(
        full=cm.compare(cm.distances(z["text"]), cm.distances(z["speech"])), halves=tr.disjoint(z)
    )


def report(split, tracks):
    feat, meta = inputs.read(split)
    both = cm.language(feat)
    table = {}
    for name, sl in SLICES.items():
        lang = {k: v[..., sl] for k, v in both.items()}
        all_x = {**lang, **{k: v[..., sl] for k, v in tracks.items()}}
        report, matches = cm.base(all_x)
        out = dict(
            signals=report,
            relations=matches,
            word_halves=tr.disjoint(lang),
            length=nuisance(feat, meta, report),
            offsets={a + "_" + b: tr.offsets(all_x[a], all_x[b]) for a, b in PAIRS},
            holdout={a + "_" + b: tr.missing(all_x[a], all_x[b]) for a, b in PAIRS},
        )
        if split == "fresh":
            out["length_residual"] = residual_length(feat, meta, sl)
            out["earlier_to_fresh"] = tr.cross_set(
                {k: v[..., sl] for k, v in cm.language(inputs.read("test")[0]).items()}, lang
            )
        table[name] = out
    return table


def run(write=False):
    norm.verify()
    physical("dev")
    tracks = physical("test")
    for name in ("test", "fresh"):
        out = report(name, tracks)
        tables.setfile(DEST / ("timing_" + name + ".json"), out, write)
        row = out["key"]
        print(name, row["relations"]["text_speech"], row["word_halves"]["different"])
        if name == "fresh":
            print(row["length_residual"])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
