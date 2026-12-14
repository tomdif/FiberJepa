"""Rebuild recall, uniform baselines and paired image intervals from full-gallery ranks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import (
    audit,
    continual_lock,
    contrasts,
    evidence,
    spoken_data,
    spoken_keys,
    tables,
)
from . import spoken_eval as ev
from .download import digest
from .robot_data import ensure

PARENT = tables.BASE
NAMES = tuple(continual_lock.RUNS)
LEAD = NAMES[0]
ALL = (PARENT, *NAMES)
ROLES = ("owner", "phrase", "shared", "alternate")
DEST = tables.FOLDER / "spoken"
TASKS = tuple(ev.tasks())


def grouping(d, spec):
    owner, phrase, common, alt = (d[k] for k in ROLES)
    n = spec["recordings"]
    ensure(
        all(v.shape == (n,) for v in (owner, phrase, common, alt))
        and all(v.dtype.kind in "iu" for v in (owner, phrase, alt))
        and common.dtype == np.bool_,
        "Invalid recording keys",
    )
    ensure(
        np.array_equal(np.unique(owner), np.arange(spec["images"]))
        and (owner[1:] >= owner[:-1]).all(),
        "Different photographs",
    )
    ensure(
        np.array_equal(np.unique(phrase), np.arange(spec["unique_text"]))
        and common.sum() == spec["text_in_training"],
        "Different captions",
    )
    first, _ = ev.first_index(phrase)
    ensure(np.array_equal(common[first][phrase], common), "Contradictory text overlap")


def possible(d, name, x, y):
    """Check that each rank triple is feasible for this query's answer set."""
    rows, gallery, label = ev.labels(d, x, y)
    values = d[name]
    ensure(
        values.shape == (len(rows), 3) and values.dtype.kind in "iu",
        "Expected integral rank counts",
    )
    higher, tied, right = values.astype(np.int64).T
    correct = np.bincount(label[gallery])[label[rows]]
    ensure(
        (
            (higher >= 0)
            & (tied >= right)
            & (right >= 1)
            & (right <= correct)
            & (higher <= len(gallery) - correct)
            & (tied - right <= len(gallery) - correct - higher)
        ).all(),
        "Impossible tie or rank",
    )
    if y == "text" and x != "rgb":
        ensure((correct == right).all(), "Identical text candidates must tie")
    return rows, len(gallery), correct


def chance(n, correct):
    """Uniform permutation of all candidates, preserving multiple correct answers."""
    ensure(n >= max(ev.K) and ((correct >= 1) & (correct <= n)).all(), "Invalid uniform gallery")
    return ev.hits(np.column_stack([np.zeros_like(correct), np.full_like(correct, n), correct]))


def read(name, part):
    path = audit.ROOT / "spoken" / name / (part + ".npz")
    meta, d = audit.checked(path, tables.identity(name))
    ref = audit.record(spoken_keys.INDEX)
    ensure(
        part in ev.PARTS
        and part == meta["split"]
        and meta["source"] == ref["source"] == digest(spoken_data.INDEX)
        and meta["batch"] == 256
        and meta["block"] == 512
        and list(ev.K) == meta["ks"]
        and meta["evaluator"] == continual_lock.EVALUATOR == digest(Path(ev.__file__)),
        "Unexpected retrieval protocol",
    )
    grouping(d, audit.record(spoken_data.INDEX)["splits"][part])
    ensure(spoken_keys.identity(d) == ref["parts"][part], "Changed recording groups")
    for key, x, y in TASKS:
        possible(d, key, x, y)
    ensure(meta["metrics"] == ev.report(d), "Reported ranks differ")
    return meta, d


def rows_for(name, part, d):
    rows = []
    for key, x, y in TASKS:
        ix, n, c = possible(d, key, x, y)
        h = ev.hits(d[key])
        expected = chance(n, c)
        masks = {"all": np.ones(len(ix), dtype=bool)}
        # An image-only query has a set of correct captions, not one specified sentence.
        if x != "rgb":
            masks["new"] = ~d["shared"][ix]
            masks["seen"] = d["shared"][ix]
        for tag, keep in masks.items():
            if not keep.any():
                continue
            rows.append(
                dict(
                    name=name,
                    part=part,
                    task=key,
                    subset=tag,
                    queries=int(keep.sum()),
                    photos=len(np.unique(d["owner"][ix[keep]])),
                    candidates=n,
                    tied=int((d[key][keep, 1] > 1).sum()),
                    **{f"r{k}": float(v) for k, v in zip(ev.K, h[keep].mean(0), strict=True)},
                    **{
                        f"uniform_r{k}": float(v)
                        for k, v in zip(ev.K, expected[keep].mean(0), strict=True)
                    },
                )
            )
    return rows


def pairs(anchor, other=None):
    """Generate only comparisons with identical query rows and answer sets."""
    for key, x, y in TASKS:
        if other is not None:
            yield key, x, anchor[key], other[key]
        elif key.startswith("predict_"):
            ref = key.replace("predict_", "direct_")
            yield key + "_vs_direct", x, anchor[key], anchor[ref]
        elif key.startswith("wrong_"):
            yield "both_vs_" + key, x, anchor["both_to_" + y], anchor[key]
        elif key.startswith("both_"):
            # A photo alone has a less restrictive target than a sentence query.
            for k in ("text", "audio"):
                if k != y:
                    source = "predict_" + k + "_to_" + y
                    yield "both_vs_" + source, x, anchor[key], anchor[source]


def compare(first, second=None, *, draws=contrasts.DRAWS):
    if second is not None:
        evidence.exact(first, second, ROLES)
    owner = first["owner"]
    photo_ids = np.unique(owner)
    new = ~first["shared"]
    groups = {"photos": {}, "recordings": {}, "new": {}}
    for label, x, left, right in pairs(first, second):
        a, b = (ev.hits(v)[:, 0] for v in (left, right))
        if x == "rgb":
            groups["photos"][label] = contrasts.Pair(a, b, scale=100)
        else:
            groups["recordings"][label] = contrasts.Pair(a, b, scale=100)
            groups["new"][label] = contrasts.Pair(a[new], b[new], scale=100)
    return {
        group: contrasts.paired(groups[group], units, draws=draws)
        for group, units in zip(groups, (photo_ids, owner, owner[new]), strict=True)
    }


def variation(rows):
    out = []
    repeat = NAMES[:3]
    pooled = {}
    for r in rows:
        if r["name"] in repeat:
            index = (r["part"], r["task"], r["subset"])
            values = pooled.setdefault(index, {})
            ensure(r["name"] not in values, "Repeated row")
            values[r["name"]] = r["r1"]
    for (part, key, tag), values in pooled.items():
        ensure(list(values) == list(repeat), "Missing repeat")
        observed = list(values.values())
        out.append(
            dict(
                part=part,
                task=key,
                subset=tag,
                **values,
                mean=float(np.mean(observed)),
                minimum=min(observed),
                maximum=max(observed),
            )
        )
    return out


def build(part, *, write=False):
    results = {}
    raw = {}
    rows = []
    for name in ALL:
        record, d = read(name, part)
        if raw:
            evidence.exact(raw[PARENT], d, ROLES)
        results[name] = record
        raw[name] = d
        rows.extend(rows_for(name, part, d))
    tables.setfile(DEST / (part + ".json"), results, write)
    tables.setfile(DEST / (part + ".csv"), tables.csv_text(rows), write)
    tables.setfile(DEST / (part + "_seeds.csv"), tables.csv_text(variation(rows)), write)
    comparisons = {}
    for ref in (PARENT, *NAMES[3:]):
        print(part, LEAD, "vs", ref, flush=True)
        comparisons[LEAD + "_vs_" + ref] = compare(raw[LEAD], raw[ref])
    for k in (LEAD, "shared12_bridge"):
        comparisons[k + "_inputs"] = compare(raw[k])
    tables.setfile(
        DEST / (part + "_paired.json"),
        dict(
            metric="top-one percentage point difference",
            unit="query photograph",
            draws=contrasts.DRAWS,
            seed=contrasts.SEED,
            paired=comparisons,
        ),
        write,
    )
    print("Verified", part, len(results), "models", len(rows), "rows", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--split", choices=ev.PARTS)
    args = p.parse_args()
    audit.start()
    for part in (args.split,) if args.split else ev.PARTS:
        build(part, write=args.write)


if __name__ == "__main__":
    main()
