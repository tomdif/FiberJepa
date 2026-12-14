"""Reproduce DROID retrieval, order controls and comparisons within a scene."""

from __future__ import annotations

import argparse

import numpy as np

from . import (
    audit,
    continual_lock,
    contrasts,
    droid_intent,
    droid_words,
    evidence,
    spoken_eval,
    spoken_report,
    tables,
)
from .robot_data import ensure

DEST = tables.FOLDER / "droid_words"
STUDY = (*tables.REPEATS, *continual_lock.RUNS)
LEAD = "shared12_s0"


def read(name, part):
    meta, data = audit.checked(droid_intent.ROOT / name / (part + ".npz"), tables.identity(name))
    spec = audit.record(droid_words.INDEX)[part]
    ensure(meta["protocol"] == droid_intent.protocol(part), "Different retrieval recipe")
    ensure(set(data) == set(droid_words.KEYS) | set(droid_intent.MODES), "Incomplete comparison")
    ensure(droid_words.identity(data) == spec["keys"], "Metadata changed")
    shape = (spec["videos"], spec["sentences"])
    for k in droid_intent.MODES:
        x = data[k]
        ensure(
            x.shape == shape and x.dtype == np.float32 and np.max(abs(x)) <= 1.0001,
            "Invalid scores",
        )
    return meta, data


def hits(score, right):
    """Uniform tie credit at the best valid answer. A repeated sentence has multiple positives."""
    ensure(
        score.shape == right.shape and right.dtype == np.bool_ and right.any(1).all(),
        "Missing label",
    )
    best = np.where(right, score, -np.inf).max(1, keepdims=True)
    ties = score == best
    order = np.column_stack(((score > best).sum(1), ties.sum(1), (ties & right).sum(1)))
    return spoken_eval.hits(order)


def matched(d, key):
    """Compare matched and unrelated descriptions in the same scene, with equal pair weights."""
    links = d["links"]
    group = d["scene"]
    outcomes = []
    scenes = []
    for a, b in zip(*np.triu_indices(len(group), 1), strict=True):
        if (
            group[a] != group[b]
            or not links[a].any()
            or not links[b].any()
            or (links[a] & links[b]).any()
        ):
            continue
        # The number of descriptions sometimes differs. Compare every cross-pair.
        score = d[key]

        def compare(i, j):
            x = score[i, links[i]][:, None]
            y = score[i, links[j]][None]
            return float(((x > y) + 0.5 * (x == y)).mean())

        outcomes.append((compare(a, b) + compare(b, a)) / 2)
        scenes.append(group[a])
    return np.asarray(scenes), np.asarray(outcomes)


def evaluate(name, d):
    rows = []
    links = d["links"]
    known = links.any(1)
    ids = d["scene"]
    measures = {}

    def add(key, subset, score, truth, groups, kind):
        n = score.shape[1]
        rate = hits(score, truth)
        uniform = spoken_report.chance(n, truth.sum(1))
        rows.append(
            dict(
                model=name,
                method=key,
                subset=subset,
                queries=len(rate),
                gallery=n,
                **{f"r{k}": float(v) for k, v in zip(spoken_eval.K, rate.mean(0), strict=True)},
                **{
                    f"uniform_r{k}": float(v)
                    for k, v in zip(spoken_eval.K, uniform.mean(0), strict=True)
                },
            )
        )
        measures[key, subset] = kind, groups, rate

    for key in droid_intent.MODES:
        if key == "from_text":
            continue
        values = d[key]
        for subset, keep in (("all", known), ("unseen_scene", known & ~d["seen_scene"])):
            add(key, subset, values[keep], links[keep], ids[keep], "scene")
        group, pref = matched(d, key)
        ensure(len(pref) > 0, "Missing matched actions")
        rows.append(
            dict(
                model=name,
                method=key,
                subset="same_scene",
                queries=len(pref),
                gallery=2,
                r1=float(pref.mean()),
                uniform_r1=0.5,
            )
        )
        measures[key, "same_scene"] = ("scene_pair", group, pref[:, None])
    for key in ("from_text", "direct_primary"):
        for subset, cols in (("text_all", np.ones(len(ids), bool)), ("text_annotated", known)):
            add(key, subset, d[key][cols].T, links[cols].T, np.arange(links.shape[1]), "sentence")
    return rows, measures


def intervals(first, other=None, *, draws=contrasts.DRAWS):
    """Bootstrap groups on a fixed gallery. Unique sentences can refer to several videos."""
    outs = {}
    for subset in ("all", "unseen_scene", "same_scene", "text_all", "text_annotated"):
        questions = {}
        groups = None
        target = "from_text" if subset.startswith("text") else "full"
        for (key, s), (_, unit, results) in first.items():
            if s != subset or (other is None and key == target):
                continue
            left = target if other is None else key
            a = first[left, s]
            b = first[key, s] if other is None else other[key, s]
            ensure(np.array_equal(a[1], b[1]) and np.array_equal(unit, b[1]), "Wrong pairing")
            if groups is None:
                groups = unit
            ensure(np.array_equal(unit, groups), "Different units")
            for i, k in enumerate(spoken_eval.K[: results.shape[1]]):
                name = left + "_vs_" + key if other is None else key
                questions[name + "_r" + str(k)] = contrasts.Pair(a[2][:, i], b[2][:, i], scale=100)
        outs[subset] = contrasts.paired(questions, groups, draws=draws)
    return outs


def run(write=False, *, names=STUDY, lead=LEAD, refs=None, dest=DEST):
    audit.start()
    if refs is None:
        refs = [tables.BASE, "shared12_bridge", "shared12_new", "shared12_sum"]
    for split in droid_words.SPLITS:
        info = {}
        rows = []
        measures = {}
        prior = None
        for name in names:
            meta, raw = read(name, split)
            if prior is None:
                prior = {k: raw[k] for k in droid_words.KEYS}
            else:
                evidence.exact(prior, raw, droid_words.KEYS)
            info[name] = meta
            records, measures[name] = evaluate(name, raw)
            rows.extend(records)
            print(
                split,
                name,
                {
                    r["subset"]: round(100 * r["r1"], 3)
                    for r in records
                    if r["method"] in ("full", "from_text")
                },
                flush=True,
            )
        tables.setfile(dest / (split + ".csv"), tables.csv_text(rows), write)
        pairs = {lead + "_vs_" + ref: intervals(measures[lead], measures[ref]) for ref in refs}
        for key in (lead, refs[0]):
            pairs[key + "_views"] = intervals(measures[key])
        tables.setfile(
            dest / (split + ".json"),
            dict(runs=info, draws=contrasts.DRAWS, seed=contrasts.SEED, comparisons=pairs),
            write,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
