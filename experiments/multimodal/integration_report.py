"""Reconstruct the language, control and transfer checks of the joint study.

The original eleven-domain panels use tables.py. This driver does not
select a model per objective. Each primary result uses the same final fit.
"""

from __future__ import annotations

import argparse
import csv
import json

from . import (
    association_report,
    audit,
    bridge_report,
    droid_report,
    external_more,
    gallery_report,
    goal_report,
    grabo_report,
    joint_lock,
    narration_report,
    object_report,
    outside_report,
    reach_report,
    tables,
)
from .download import digest
from .robot_data import ensure

OUTPUT = tables.FOLDER / "joint"
LEAD = joint_lock.PRIMARY
PARENT = "shared12_s0"
RAW = "integrated_s0"
FINAL = tuple(joint_lock.RUNS)
PANEL = (PARENT, *FINAL)
LANGUAGE = (*PANEL, RAW)
ALT = "fiber13_nogoal"
REACH = {
    LEAD: (True, ("direct", "cue", "constant", "swap", "cycle", "hold")),
    ALT: (False, ("direct", "slots")),
    **{k: (True, ("direct",)) for k in FINAL if k not in (LEAD, ALT)},
    PARENT: (False, ("direct",)),
}


def language(write):
    contrasts = [(LEAD, n) for n in LANGUAGE if n != LEAD]
    for split in ("dev", "test"):
        bridge_report.run(LANGUAGE, split, contrasts, OUTPUT / "written", write)
        for corpus in ("bridge", "droid"):
            narration_report.run(LANGUAGE, corpus, split, contrasts, OUTPUT / "narration", write)
    droid_report.run(
        write, names=PANEL, lead=LEAD, refs=[n for n in PANEL if n != LEAD], dest=OUTPUT / "droid"
    )


def action(write):
    ensure(
        all(trained == (name in FINAL and name != ALT) for name, (trained, _) in REACH.items()),
        "Slot practice",
    )
    reach_report.score(REACH, "joint", LEAD + "_direct", ALT + "_direct", write)


def captions(write):
    gallery_report.score(PANEL, PARENT, OUTPUT / "captions", write=write)
    association_report.run("integration", write=write)
    object_report.run("integration", write)


def transfer(write):
    grabo_report.run(write, names=PANEL, output=OUTPUT / "navigation")
    external_more.run("integration", write)
    outside_report.run(
        write, models=("unified_s0", "adaptive11_s0", LEAD), output=OUTPUT / "sensors"
    )


def narration_summary(data, rows):
    def value(name, method):
        group = [
            r
            for r in rows
            if r["model"] == name and r["method"] == method and r["subset"] == "novel"
        ]
        ensure(len(group) == 1 and int(group[0]["queries"]) == 967, "Novel cohort")
        return float(group[0]["mean"])

    def paired(key, metric, a, b, scale):
        info = data["paired"][key]["clips_novel"][metric]
        ensure(
            info["n"] == 967 and abs((a - b) * scale - info["difference"]) < 1e-5,
            "Unmatched narration results",
        )
        return dict(
            primary=a,
            comparison=b,
            interval=info["ci95"],
            difference=info["difference"],
            units=info["units"],
        )

    reference = "fiber13_written"
    result = dict(
        spoken_pp=paired(
            LEAD + "_vs_" + reference,
            "spoken",
            value(LEAD, "spoken"),
            value(reference, "spoken"),
            100,
        )
    )
    for key in (LEAD, RAW):
        for other in ("passive", "wrong_audio"):
            name = "error_" + other
            result[key + "_vs_" + other] = paired(
                key + "_controls",
                "error_audio_vs_" + name,
                value(key, "error_audio"),
                value(key, name),
                1,
            )
    return result


def reach_summary(data):
    primary = LEAD + "_direct"
    reference = ALT + "_direct"
    ensure(
        data["primary"] == primary and data["reference"] == reference and data["cohort"] == "joint",
        "Wrong reach comparison",
    )
    totals = data["totals"]["pooled"]
    contrast = data["primary_minus_other_pp"]["pooled"]["vs_" + reference + "_by_50"]
    a, b = [totals[k]["50"] for k in (primary, reference)]
    ensure(
        contrast["n"] == totals[primary]["n"] == totals[reference]["n"] == 1024
        and abs((a - b) * 100 / 1024 - contrast["difference"]) < 1e-6,
        "Paired controls",
    )
    return dict(
        primary_count=a,
        comparison_count=b,
        difference=contrast["difference"],
        interval=contrast["ci95"],
        queries=1024,
    )


def primary(write):
    scores = OUTPUT / "narration/bridge_test.json"
    controls = goal_report.DEST / "reach_joint.json"
    narration = audit.record(scores)
    goals = audit.record(controls)
    identity = tables.identity(LEAD)
    ensure(
        identity == goals["weights"][LEAD] == narration["runs"][LEAD]["model"],
        "Different primary weights",
    )
    with scores.with_suffix(".csv").open() as f:
        rows = list(csv.DictReader(f))
    data = dict(
        name=LEAD,
        model=identity,
        registration=digest(joint_lock.LOCK),
        narration=digest(scores),
        reach=digest(controls),
        movement=reach_summary(goals),
        language=narration_summary(narration, rows),
    )
    tables.setfile(OUTPUT / "primary.json", data, write)
    print(json.dumps(data, indent=2))


REPORTS = dict(
    language=language, action=action, captions=captions, transfer=transfer, primary=primary
)


def run(which, *, write=False):
    audit.start()
    for name, job in REPORTS.items():
        if which in (name, "all"):
            job(write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("section", choices=(*REPORTS, "all"))
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    run(a.section, write=a.write)
