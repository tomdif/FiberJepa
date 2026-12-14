"""Reconstruct Flickr8k top-k recall, first-stage comparisons and uncertainty."""

from __future__ import annotations

import argparse

import numpy as np

from . import (
    audit,
    contrasts,
    evidence,
    flickr,
    flickr_data,
    spoken_data,
    spoken_eval,
    spoken_keys,
    tables,
)
from . import spoken_report as sr
from .robot_data import ensure

OUTPUT = tables.FOLDER / "flickr"


def check(d, speaker, info):
    sr.grouping(d, info)
    ensure(spoken_keys.identity(d) == info["keys"], "Changed caption identities")
    ensure(
        speaker.shape == d["owner"].shape
        and speaker.dtype.kind == "i"
        and np.array_equal(np.unique(speaker), np.arange(info["speakers"]))
        and spoken_data.identity(speaker) == info["speaker_groups"],
        "Wrong speakers",
    )
    ensure(np.array_equal(d["owner"], np.repeat(np.arange(info["images"]), 5)), "Wrong image group")
    for key, x, y in sr.TASKS:
        sr.possible(d, key, x, y)
    return spoken_eval.report(d)


def read(name):
    info = audit.record(flickr_data.INDEX)
    ensure((info["images"], info["recordings"]) == (1000, 5000), "Unexpected split")
    meta, raw = audit.checked(flickr.DEST / (name + ".npz"), tables.identity(name))
    ensure(all(meta[k] == v for k, v in flickr.protocol().items()), "Different evaluation")
    speaker = raw.pop("speaker")
    ensure(meta["metrics"] == check(raw, speaker, info), "Inconsistent scores")
    return meta, raw, speaker


def paired(left, right, speaker, *, draws=contrasts.DRAWS):
    result = sr.compare(left, right, draws=draws)
    speech = {}
    for key, x, a, b in sr.pairs(left, right):
        if x == "audio":
            speech[key] = contrasts.Pair(
                spoken_eval.hits(a)[:, 0], spoken_eval.hits(b)[:, 0], scale=100
            )
    result["speaker"] = contrasts.paired(speech, speaker, draws=draws)
    return result


def run(write=False):
    audit.start()
    records = {}
    raw = {}
    ids = None
    rows = []
    for name in sr.ALL:
        meta, values, speaker = read(name)
        if ids is None:
            ids = speaker
        else:
            ensure(np.array_equal(speaker, ids), "Different recordings")
            evidence.exact(raw[sr.PARENT], values, sr.ROLES)
        records[name] = meta
        raw[name] = values
        rows.extend(sr.rows_for(name, "test", values))
    tables.setfile(OUTPUT / "test.csv", tables.csv_text(rows), write)
    tables.setfile(OUTPUT / "test_seeds.csv", tables.csv_text(sr.variation(rows)), write)
    tables.setfile(OUTPUT / "test.json", records, write)
    comparisons = {
        sr.LEAD + "_vs_" + k: paired(raw[sr.LEAD], raw[k], ids) for k in (sr.PARENT, *sr.NAMES[3:])
    }
    for k in (sr.LEAD, "shared12_bridge"):
        comparisons[k + "_inputs"] = paired(raw[k], None, ids)
    tables.setfile(
        OUTPUT / "test_paired.json",
        dict(
            metric="top-one percentage point difference",
            draws=contrasts.DRAWS,
            seed=contrasts.SEED,
            paired=comparisons,
        ),
        write,
    )
    print("Verified", len(records), "models on 1,000 images and 5,000 recordings.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
