"""Reconstruct the crossed photograph and description trials from numerical ranks."""

from __future__ import annotations

import argparse

import numpy as np

from . import association_eval as ev
from . import audit, contrasts, spoken_eval, spoken_report, tables
from .download import digest
from .robot_data import ensure

ROOT = tables.FOLDER / "association"
STUDIES = {
    "preview": ("unified_s0", "shared12_s0"),
    "continual": spoken_report.ALL,
    "integration": ("fiber13_s0",),
}


def read(name, part, *, preliminary=False):
    file = ev.DEST / part / (name + ".npz")
    actual = audit.record(file.with_suffix(".json"))
    if preliminary:
        ensure(part == "dev", "Test requires registration")
        archive = {"unified_s0": "multimodal", "shared12_s0": "multimodal-twelve"}[name]
        manifest = audit.record(audit.PAPER.parent / "artifacts" / (archive + ".json"))
        weight = manifest["files"]["models/multimodal/" + name + ".pt"]["sha256"]
    else:
        weight = tables.identity(name)
    expected = dict(model=weight, sha256=digest(file), **ev.spec(part))
    ensure(actual == expected, "Scores or model changed")
    d = audit.arrays(file)
    ensure(
        set(d)
        == {"owner", "phrase", "shared", "rows", "audio", "text", "text_scores", "audio_scores"},
        "Unexpected columns",
    )
    ev.check_groups(d, part)
    return d, actual


def decisions(scores, arm):
    values = scores[:, :2].mean(1) if arm == "reciprocal" else scores[:, ev.SELECT.index(arm)]
    best = values == values.max(1, keepdims=True)
    credit = best / best.sum(1, keepdims=True)
    return credit[np.arange(len(credit)), np.arange(len(credit)) % 2]


def evaluate(d, target, *, draws=contrasts.DRAWS):
    y = d[target]
    scores = d[target + "_scores"]
    index = d["rows"].ravel()
    pairs = len(d["rows"])
    groups = np.repeat(np.arange(pairs), 2 * ev.TRIALS)
    n = len(index)
    gallery = len(d["phrase"])
    ensure(y.shape == (n, len(ev.METHODS), 3) and y.dtype.kind == "i", "Ranks")
    ensure(
        scores.shape == (n, 3, 2) and np.isfinite(scores).all() and np.abs(scores).max() <= 1.00001,
        "Association score",
    )
    valid = np.bincount(d["phrase"])[d["phrase"][index], None]
    higher, tied, good = y.transpose(2, 0, 1)
    ensure(
        (tied >= good).all()
        and (good >= 1).all()
        and (good <= valid).all()
        and (higher >= 0).all()
        and (higher + tied - good <= gallery - valid).all(),
        "Impossible rank",
    )
    methods = dict(zip(ev.METHODS, y.transpose(1, 0, 2), strict=True))
    details = {}
    rows = {}
    partner = {}
    for arm, values in methods.items():
        hits = spoken_eval.hits(values)
        rates = hits.mean(0)
        top = hits[:, 0]
        rows[arm] = top
        both = top.reshape(-1, 2).prod(1)
        result = dict(
            recall=rates.tolist(), both=float(both.mean()), ties=int((values[:, 1] > 1).sum())
        )
        if arm in ev.SELECT:
            credit = decisions(scores, arm)
            partner[arm] = credit
            for case, ref in ((1, "given"), (0, "wrong")):
                keep = credit == case
                ensure(
                    np.array_equal(values[keep], methods[ref][keep]), "Different choice and ranking"
                )
            result.update(
                partner=float(credit.mean()),
                both_partners=float(credit.reshape(-1, 2).prod(1).mean()),
                ambiguous=int((credit == 0.5).sum()),
            )
        details[arm] = result
    image = rows["image"].reshape(pairs, ev.TRIALS, 2).sum(1)
    audio = rows["options"].reshape(-1, 2).sum(1)
    ensure((image <= 1 + 1e-8).all() and (audio <= 1 + 1e-8).all(), "Single input leaked an answer")
    changes = {
        k: contrasts.Pair(rows["reciprocal"], rows[k], scale=100) for k in rows if k != "reciprocal"
    }
    half = np.full(n, 0.5)
    changes["ceiling"] = contrasts.Pair(rows["reciprocal"], half, scale=100)
    changes["partner_chance"] = contrasts.Pair(partner["reciprocal"], half, scale=100)
    pair = contrasts.paired(changes, groups, draws=draws)
    return dict(
        queries=n, picture_pairs=pairs, gallery=gallery, methods=details, reciprocal_minus=pair
    )


def run(study, write=False):
    audit.start()
    for part in ("dev",) if study == "preview" else ev.PARTS:
        reports = {}
        for name in STUDIES[study]:
            d, meta = read(name, part, preliminary=study == "preview")
            result = {key: evaluate(d, key) for key in ev.TARGETS}
            reports[name] = dict(receipt=meta, **result)
            print(
                part,
                name,
                {
                    key: round(100 * v["recall"][0], 2)
                    for key, v in result["text"]["methods"].items()
                },
                flush=True,
            )
        tables.setfile(ROOT / (study + "_" + part + ".json"), reports, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=STUDIES)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    run(args.study, args.write)
