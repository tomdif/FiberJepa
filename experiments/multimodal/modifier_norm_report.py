"""Rebuild the speech and text interference tests, keeping requests paired."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from fiberjepa.modifier import codes
from fiberjepa.steering import CHECKPOINT

from . import modifier_data as data
from . import modifier_fit as ref
from . import modifier_norm as study
from .download import digest
from .modifier_followup import VOICES, previous, requests
from .modifier_report import DEST, mean, strata
from .robot_data import ensure


def read(split):
    if split == "fresh":
        rows, voices, folder = requests(), VOICES, study.ROOT / split
    elif split == "test":
        rows, voices, folder = data.rows_for(split), data.voices_for(split), data.ROOT / split
    else:
        raise ValueError("Unknown request set")
    meta = json.loads((folder / "features.json").read_text())
    ensure(
        meta["checkpoint"] == CHECKPOINT
        and meta["split"] == split
        and meta["phrases"] == list(map(list, rows))
        and meta["voices"] == list(map(list, voices)),
        "Wrong request metadata",
    )
    n = len(rows)
    if split == "fresh":
        ensure(
            len(meta["waveforms"]) == len(set(meta["waveforms"])) == len(meta["samples"]) == 4 * n
            and set(meta["waveforms"]).isdisjoint(previous())
            and min(meta["samples"]) > 0,
            "Wrong voice set",
        )
    with np.load(folder / "features.npz", allow_pickle=False) as f:
        feat = dict(f)
    ensure(
        feat["text"].shape == (n, 320)
        and feat["audio"].shape == (4, n, 320)
        and all(np.isfinite(v).all() for v in feat.values())
        and meta["arrays"] == {k: data.data_sha(v) for k, v in feat.items()},
        "Wrong features",
    )
    np.testing.assert_array_equal(feat["labels"], [k for _, k in rows])
    return feat, meta


def predictions(split, n):
    out = {}
    for mode in (*ref.ARMS, *study.MODES):
        block = []
        for seed in ref.SEEDS:
            with np.load(study.ROOT / split / f"{mode}_{seed}.npz", allow_pickle=False) as f:
                a, c = f["logits"], f["codes"]
            ensure(
                a.shape == (5, n, 6) and np.isfinite(a).all() and c.shape == (5, n), "Wrong outputs"
            )
            np.testing.assert_array_equal(
                c, codes(torch.from_numpy(a).flatten(0, 1)).reshape(5, n).numpy()
            )
            if mode in ref.ARMS and split == "test":
                with np.load(
                    data.ROOT / split / (ref.comparison(mode, seed) + ".npz"), allow_pickle=False
                ) as f:
                    np.testing.assert_array_equal(c, f["codes"])
            block.append(c)
        out[mode] = np.stack(block)
    return out


def report(split):
    y = read(split)[0]["labels"]
    pred = predictions(split, len(y))
    w = strata(y, 240715)
    stats = {}
    for tag, sel, control in (
        ("speech", slice(1, None), "voice"),
        ("written", slice(0, 1), "writing"),
    ):
        hits = {k: (v[:, sel] == y) for k, v in pred.items()}
        raw = {k: v.mean((0, 1)) for k, v in hits.items()}
        rates = {
            k: dict(
                **mean(raw[k], w),
                counts=v.sum(2).tolist(),
                per_class=[float(raw[k][y == c].mean()) for c in range(7)],
            )
            for k, v in hits.items()
        }
        differences = {}
        for a, b in [
            ("separate", "both"),
            ("rotation", "both"),
            ("shuffled", "both"),
            ("rotation", "separate"),
            ("rotation", "shuffled"),
            *((a, control) for a in ("both", "separate", "rotation", "shuffled")),
        ]:
            differences[a + "-" + b] = mean(raw[a] - raw[b], w)
        stats[tag] = dict(rates=rates, difference=differences)
    return stats


def run(write=False):
    study.verify()
    res = dict(
        seal=digest(study.LOCK), seeds=list(ref.SEEDS), fresh=report("fresh"), test=report("test")
    )
    save = DEST / "normalization.json"
    if write:
        save.parent.mkdir(parents=True, exist_ok=True)
        save.write_text(json.dumps(res, sort_keys=True, indent=2, allow_nan=False) + "\n")
    ensure(res == json.loads(save.read_text()), "Comparison table changed")
    for split in ("fresh", "test"):
        for tag, r in res[split].items():
            lines = {k: round(100 * v["estimate"], 2) for k, v in r["rates"].items()}
            print(split, tag, lines)
            for k, v in r["difference"].items():
                print(k, "%.2f [%.2f, %.2f]" % tuple(100 * x for x in (v["estimate"], *v["ci95"])))
    return res


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    run(cli.parse_args().write)
