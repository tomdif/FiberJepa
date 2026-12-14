"""Estimate transfer from a sensor withheld during caption training and absent at test time."""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import (
    audit,
    contrasts,
    evidence,
    flickr_report,
    object_report,
    spoken_eval,
    spoken_report,
    tables,
    teaching_lock,
)
from .download import digest
from .robot_data import ensure

DEST = tables.FOLDER / "teaching"
PAIRS = {
    "audio": ("rgb", "text"),
    "text": ("audio", "rgb"),
    "rgb": ("text", "audio"),
}


def comparisons(raw, *, draws=contrasts.DRAWS):
    """Cluster by picture, pairing the draws across seeds and conditions."""
    anchor = raw["shared12_s0"]
    owner = anchor["owner"]
    for other in raw.values():
        evidence.exact(anchor, other, spoken_report.ROLES)
    views = {"images": np.unique(owner), "recordings": owner, "unseen": owner[~anchor["shared"]]}
    needs = {k: {} for k in views}
    points = {}
    for missing, (a, b) in PAIRS.items():
        for src, dest in ((a, b), (b, a)):
            for approach in ("predict", "direct"):
                key = f"{approach}_{src}_to_{dest}"
                pairs = []
                for seed in teaching_lock.SEEDS:
                    left = raw[f"shared12_s{seed}"]
                    right = raw[f"omit_{missing}_s{seed}"]
                    pairs.append([spoken_eval.hits(r[key])[:, 0] for r in (left, right)])
                for view in ["images"] if src == "rgb" else ["recordings", "unseen"]:
                    panel = np.asarray(pairs)
                    if view == "unseen":
                        panel = panel[:, :, ~anchor["shared"]]
                    ensure(panel.shape == (3, 2, len(views[view])), "Repeat or group missing")
                    values = list(zip(teaching_lock.SEEDS, panel, strict=True))
                    values.append(("mean", panel.mean(0)))
                    for tag, (x, y) in values:
                        name = f"{key}_{view}_{tag}"
                        ensure(name not in points and missing not in (src, dest), "Query leakage")
                        needs[view][name] = contrasts.Pair(x, y, scale=100)
                        points[name] = dict(
                            missing=missing,
                            method=approach,
                            source=src,
                            target=dest,
                            subset=view,
                            seed=tag,
                            full=100 * float(x.mean()),
                            pair=100 * float(y.mean()),
                        )
    for view, unit in views.items():
        result = contrasts.paired(needs[view], unit, draws=draws)
        for name, item in result.items():
            points[name].update(item)
    return points


def retrieval(part, *, write=False):
    ensure(part in ("val", "flickr"), "Unknown gallery")
    out = {}
    evidence_hashes = {}
    group = (*object_report.FITS, *teaching_lock.RUNS)
    for name in group:
        if part == "val":
            meta, raw = spoken_report.read(name, part)
        else:
            meta, raw, _ = flickr_report.read(name)
        out[name] = raw
        evidence_hashes[name] = dict(model=meta["model"], ledger=meta["sha256"])
    report = comparisons(out)
    summary = dict(part=part, evidence=evidence_hashes, draws=contrasts.DRAWS, comparisons=report)
    tables.setfile(DEST / (part + ".json"), summary, write)
    csv = []
    for d in report.values():
        row = d.copy()
        row["low"], row["high"] = row.pop("ci95")
        csv.append(row)
    tables.setfile(DEST / (part + ".csv"), tables.csv_text(csv), write)
    return report


def run(write=False):
    lock = audit.record(teaching_lock.LOCK)
    ensure(tuple(lock) == tuple(teaching_lock.RUNS), "Missing pair controls")
    objects = object_report.run("teaching", write)
    panel = retrieval("val", write=write)
    other = retrieval("flickr", write=write)
    mean = objects["photo"]["mean"]

    def image(which):
        return float(
            100
            * np.mean(
                [
                    objects["records"][p[which]]["scores"]["rgb_memory"]["map"]
                    for p in objects["photo"]["pairs"]
                ]
            )
        )

    summary = dict(
        registration=digest(teaching_lock.LOCK),
        image_probe=dict(
            full=image(0),
            pair=image(1),
            difference=100 * mean["change"],
            ci95=[100 * v for v in mean["interval"]],
        ),
        audio_to_rgb=panel["predict_audio_to_rgb_recordings_mean"],
        text_to_audio=panel["predict_text_to_audio_recordings_mean"],
        flickr_audio_to_rgb=other["predict_audio_to_rgb_recordings_mean"],
        flickr_text_to_audio=other["predict_text_to_audio_recordings_mean"],
    )
    tables.setfile(DEST / "primary.json", summary, write)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    print(json.dumps(run(p.parse_args().write), indent=2))
