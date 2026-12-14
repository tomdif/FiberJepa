"""Audit spoken robot retrieval, command swaps and the three matched sampling contrasts."""

from __future__ import annotations

import argparse
import hashlib

import numpy as np

from . import (
    audit,
    bridge_data,
    bridge_overlap,
    bridge_report,
    contrasts,
    droid_words,
    integration_lock,
    narration_data,
    spoken_eval,
    spoken_report,
    tables,
)
from . import narration_eval as ev
from .robot_data import ensure

OUTPUT = tables.FOLDER / "narration"
FOLLOWUP = tables.FOLDER / "grounding_followup"
DROID_KEYS = {
    "dev": "3c7b61c935cf13a0abf5764721398f16c6ce60cc470d13f335ce07b690b29527",
    "test": "3434f793886dd3c38ab893ad0af0e38447fb6f111210dfbd89d8a6c3bd7bf44a",
}
ROBOT = ("spoken", "via_text", "text")


def signature(d):
    return hashlib.sha256(
        b"".join(d[k].tobytes() for k in ("episode", "group", "links"))
    ).hexdigest()


def gallery(d, key):
    links = d["links"]
    valid = links.any(1)
    if key in ROBOT:
        return links[valid]
    if key == "to_text":
        return np.eye(links.shape[1], dtype=bool)
    return links.T


def validate_orders(d):
    for key in ev.TRACKS:
        answers = gallery(d, key)
        n, m = answers.shape
        rank = d["rank_" + key]
        ensure(rank.shape == (n, 2, 3) and rank.dtype.kind in "iu", "Rank layout changed")
        a, t, g = rank.astype(np.int64).transpose(2, 0, 1)
        y = answers.sum(1, keepdims=True)
        ensure(
            ((a >= 0) & (t >= g) & (g >= 1) & (g <= y) & (a + t - g <= m - y)).all(),
            "Impossible tied order",
        )
        if key in ("text", "text_scene"):
            ensure(np.array_equal(rank[:, 0], rank[:, 1]), "Different writing by voice")


def validate(name, corpus, part, d):
    spec = audit.record(bridge_data.INDEX if corpus == "bridge" else droid_words.INDEX)[part]
    n, m = spec["videos"], spec["sentences"]
    links = d["links"]
    ensure(
        links.dtype == np.bool_ and links.shape == (n, m) and links.any(0).all(),
        "Missing candidate",
    )
    ensure(
        d["episode"].shape == d["group"].shape == (n,) and len(np.unique(d["episode"])) == n,
        "Repeated episode",
    )
    ensure(
        d["known"].shape == d["common"].shape == (m,)
        and d["known"].dtype == d["common"].dtype == np.bool_,
        "Invalid language metadata",
    )
    ref = audit.record(bridge_overlap.INDEX)[corpus + "_" + part]
    flags = np.stack([np.zeros(m, dtype=bool), d["known"], d["common"]])
    ensure(
        hashlib.sha256(flags.tobytes()).hexdigest() == ref["flags"]
        and links[:, ~d["known"]].sum() == ref["linked_novel"],
        "Changed label history",
    )
    if corpus == "bridge":
        _, original = bridge_report.read(name, part)
        for a, b in (("episode", "episode"), ("group", "session"), ("alternative", "alternative")):
            ensure(np.array_equal(d[a], original[b]), "Unpaired recordings")
        ensure(
            (links.sum(1) == 1).all() and np.array_equal(links.argmax(1), original["label"]),
            "Mismatched labels",
        )
        ensure(
            d["errors"].shape == (n, 2, len(ev.CUES), 7) and (d["errors"] >= 0).all(),
            "Missing errors",
        )
        for i, k in enumerate(("passive", "guided", "swapped")):
            ensure(
                np.allclose(
                    d["errors"][:, :, i], original["error_" + k][:, None], rtol=1e-5, atol=1e-5
                ),
                "Changed writing control",
            )
        for key, other in (("text", "full"), ("text_scene", "from_text")):
            ensure(
                np.allclose(
                    spoken_eval.hits(d["rank_" + key][:, 0]).mean(0),
                    spoken_eval.hits(original["rank_" + other]).mean(0),
                    atol=2 / m,
                    rtol=0,
                ),
                "Unmatched written retrieval",
            )
    else:
        ensure(
            signature(d) == DROID_KEYS[part] and int(links.sum()) == spec["links"],
            "DROID membership changed",
        )
    expected = {"links", "episode", "group", "known", "common", *("rank_" + k for k in ev.TRACKS)}
    if corpus == "bridge":
        expected.update(("alternative", "errors"))
    ensure(set(d) == expected, "Unexpected fields")
    validate_orders(d)


def read(name, corpus, part):
    path = ev.ROOT / name / corpus / (part + ".npz")
    meta, d = audit.checked(path, tables.identity(name))
    ensure(meta == ev.receipt(name, corpus, part, path), "Changed synthesis or model")
    validate(name, corpus, part, d)
    return meta, d


def subsets(d, robot):
    known = d["known"]
    common = d["common"]
    if robot:
        links = d["links"][d["links"].any(1)]
        # Reject the entire query if even one valid sentence occurred in training.
        known = links[:, known].any(1)
        common = ~links[:, ~common].any(1)
    return dict(
        all=np.ones(len(known), bool), novel=~known, known=known, new_familiar_words=~known & common
    )


def measure(name, d):
    rows = []
    estimates = {}

    def save(key, x, is_robot, kind, size=None, counts=None):
        groups = subsets(d, is_robot)
        for subset, mask in groups.items():
            if not mask.any():
                continue
            v = x[mask]
            estimates[is_robot, subset, key] = v.mean(1)[:, 0]
            row = dict(
                model=name,
                subset=subset,
                queries=int(mask.sum()),
                method=key,
                unit=kind,
                mean=float(v[:, :, 0].mean()),
                us=float(v[:, 0, 0].mean()),
                uk=float(v[:, 1, 0].mean()),
            )
            if size is not None:
                base = spoken_report.chance(size, counts[mask])
                row.update(
                    gallery=size,
                    uniform_r1=float(base[:, 0].mean()),
                    r5=float(v[:, :, 1].mean()),
                    r10=float(v[:, :, 2].mean()),
                )
            rows.append(row)

    for k in ev.TRACKS:
        order = d["rank_" + k]
        a = gallery(d, k)
        hits = spoken_eval.hits(order.reshape(-1, 3)).reshape(len(order), 2, 3)
        save(k, hits, k in ROBOT, "rank1", a.shape[1], a.sum(1))
    if "errors" in d:
        for j, k in enumerate(ev.CUES):
            save(
                "error_" + k,
                d["errors"][:, :, j].mean(-1, keepdims=True, dtype=np.float64),
                True,
                "mae",
            )
    return rows, estimates


def paired(d, x, y=None, draws=contrasts.DRAWS):
    result = {}
    group = d["group"][d["links"].any(1)]
    for robot in (True, False):
        for subset, mask in subsets(d, robot).items():
            if subset not in ("all", "novel") or not mask.any():
                continue
            units = group if robot else np.arange(len(mask))
            metrics = [k for r, s, k in x if (r, s) == (robot, subset)]
            if y is None:
                pairs = [("spoken", "via_text"), ("spoken", "text")]
                for hint in ("audio", "translation", "writing"):
                    pairs.extend(
                        [
                            ("error_" + hint, "error_passive"),
                            ("error_" + hint, "error_wrong_" + hint),
                        ]
                    )
                second = x
            else:
                pairs = [(k, k) for k in metrics]
                second = y
            tests = {
                a if a == b else a + "_vs_" + b: contrasts.Pair(
                    x[robot, subset, a],
                    second[robot, subset, b],
                    scale=1 if a.startswith("error_") else 100,
                )
                for a, b in pairs
                if a in metrics and b in metrics
            }
            if tests:
                key = ("clips_" if robot else "sentences_") + subset
                result[key] = contrasts.paired(tests, units[mask], draws=draws)
    return result


def run(names, corpus, part, comparisons, output=OUTPUT, write=False):
    rows = []
    stats = {}
    records = {}
    pairs = {}
    for name in names:
        records[name], d = read(name, corpus, part)
        scores, stats[name] = measure(name, d)
        rows.extend(scores)
        pairs[name + "_controls"] = paired(d, stats[name])
        print(
            name,
            corpus,
            part,
            {
                r["method"]: round(r["mean"], 5)
                for r in scores
                if r["subset"] == "all"
                and r["method"]
                in ("spoken", "text", "via_text", "to_text", "error_audio", "error_passive")
            },
            flush=True,
        )
    for a, b in comparisons:
        pairs[a + "_vs_" + b] = paired(d, stats[a], stats[b])
    stem = corpus + "_" + part
    tables.setfile(output / (stem + ".csv"), tables.csv_text(rows), write)
    tables.setfile(
        output / (stem + ".json"),
        dict(runs=records, draws=contrasts.DRAWS, seed=contrasts.SEED, paired=pairs),
        write,
    )


def pilots(write=False):
    integration_lock.pilots()
    integration_lock.followup()
    a, b, c, d = integration_lock.FOLLOWUP
    names = (*bridge_report.PILOTS, a, b, c, d)
    pairs = [(a, "ground_plain"), (a, "ground_future"), (b, a), (c, a), (d, b), (d, c)]
    for corpus in narration_data.CORPORA:
        run(names, corpus, "dev", pairs, write=write)
    selections = ("ground_plain", "ground_future", a, b, c, d)
    bridge_report.run(selections, "dev", pairs, FOLLOWUP, write)
    bridge_report.captions(selections, "dev", pairs, FOLLOWUP, write)
    from . import grabo_report

    grabo_report.run(write, names, FOLLOWUP / "navigation", ("dev",))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    pilots(p.parse_args().write)
