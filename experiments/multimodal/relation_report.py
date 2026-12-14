"""Rebuild the registered cross-sensor comparisons without recordings or embeddings."""

import argparse

import numpy as np

from fiberjepa import relations

from . import agreement_data as data
from . import agreement_fit as first
from . import agreement_report as earlier
from . import audit, contrasts, droid_more, tables
from . import relation_fit as fit
from . import relation_lock as lock
from .download import digest
from .robot_data import ensure, valid_rows

OUT = tables.FOLDER / "relations"
KEYS = ("balanced", "clean", "located", "flagged", "forced")
PRIOR = "predictive"


def tracks(part):
    """Reconstruct all time and pair indices from the stripped archive index."""
    source = audit.record(droid_more.INDEX)[part]
    ids = np.asarray([s[0] for s in source["starts"]], dtype=np.int32)
    episode = np.repeat(ids, 48)
    step = np.tile(np.arange(48), len(ids))
    rows = valid_rows(episode, step)
    pairs = data.pairing("droid", part, episode[rows])
    selected = rows[pairs.ravel()]
    cols = dict(row=selected, episode=episode[selected], pair=np.repeat(np.arange(len(pairs)), 8))
    ensure(
        len(selected) == 8 * (len(ids) // 2) and len(set(cols["episode"])) == 2 * len(pairs),
        "Missing pair",
    )
    return (
        cols,
        np.array(source["seen"])[selected // 48],
        np.array(source["scene"])[selected // 48],
    )


def inspect(part, source, name, entry, reference, *, fresh=False):
    path = fit.ROOT / name / (("fresh_" if fresh else "") + part) / (source + ".npz")
    signature = audit.record(path.with_suffix(".json"))
    a = audit.arrays(path)
    names = lock.reference()[first.PREFIX + "_predictive"]["training"][source.split("_")[0]][
        "names"
    ]
    stamp = (
        audit.record(droid_more.INDEX)[part]["sha256"]
        if fresh
        else audit.pack_hash(source.split("_")[0], part)
    )
    ensure(set(a) == {"row", "episode", "pair", "prediction"}, "Unexpected array")
    pred = a.pop("prediction")
    ensure(
        all(np.array_equal(a[k], reference[k]) and a[k].dtype == reference[k].dtype for k in a),
        "Different swap or query",
    )
    n = len(a["row"])
    ensure(pred.shape == (n, len(names) + 1, len(names) + 1), "Incomplete output")
    expected = dict(
        parent=entry["parent"],
        weight=entry["weight"],
        head=entry["sha256"],
        source=stamp,
        sha256=digest(path),
        **data.fingerprint(data.Panel(pred, a, tuple(names))),
    )
    ensure(signature == expected, "Unexpected score manifest")
    return pred


def summary(pred, names):
    s = earlier.measures(pred)
    return {
        **{k: float(s[k].mean()) for k in KEYS},
        "sensors": dict(zip(names, s["specific"].tolist(), strict=True)),
    }


def fresh(part, registered, old):
    standard = old[first.PREFIX + "_predictive"]
    names = standard["training"]["droid"]["names"]
    tracking, seen, scene = tracks(part)
    predictions = {}
    for k in (PRIOR, *relations.MODES):
        name = first.PREFIX + "_" + PRIOR if k == PRIOR else fit.PREFIX + "_" + k
        entry = standard if k == PRIOR else registered[name]
        predictions[k] = inspect(part, "droid", name, entry, tracking, fresh=True)
    result = {}
    for group, select in (("all", np.ones_like(seen)), ("outside", ~seen), ("inside", seen)):
        pairs = tracking["pair"][select]
        heads = {k: summary(y[select], names) for k, y in predictions.items()}
        arrays = {k: earlier.measures(y[select]) for k, y in predictions.items()}
        deltas = {}
        for k in (PRIOR, "roles", "latent", "transfer"):
            comparisons = {
                metric: contrasts.Pair(arrays["history"][metric], arrays[k][metric], scale=100)
                for metric in KEYS
            }
            deltas["history_minus_" + k] = contrasts.paired(comparisons, pairs)
        result[group] = dict(
            rows=len(pairs),
            episodes=len(np.unique(tracking["episode"][select])),
            scenes=len(np.unique(scene[select])),
            pairs=len(np.unique(pairs)),
            heads=heads,
            contrasts=deltas,
        )
    return result


def original(part, registered, old):
    prior = first.PREFIX + "_" + PRIOR
    sources = (*data.DOMAINS, "soundact_same")
    order = (PRIOR, *relations.MODES)
    blocks = {k: {} for k in order}
    records = {k: {} for k in order}
    for source in sources:
        report, per_pair = earlier.ledger(source, part, prior, old[prior])
        blocks[PRIOR][source] = per_pair
        records[PRIOR][source] = {s: report[s] for s in (*KEYS, "sensors")}
        reference = audit.arrays(first.ROOT / prior / part / (source + ".npz"))
        for mode in relations.MODES:
            name = fit.PREFIX + "_" + mode
            pred = inspect(part, source, name, registered[name], reference)
            records[mode][source] = summary(pred, report["names"])
            blocks[mode][source] = (
                earlier.measures(pred)["balanced"].reshape(len(per_pair), -1).mean(1)
            )
    differences = {}
    for k in order:
        records[k]["macro"] = {
            s: float(np.mean([records[k][source][s] for source in data.DOMAINS])) for s in KEYS
        }
        if k != "history":
            differences["history_minus_" + k] = earlier.compare(
                data.DOMAINS, blocks["history"], blocks[k]
            )
    return dict(heads=records, contrasts=differences)


def study(write=False):
    registered, old = lock.run(), lock.reference()
    table = []
    for part in ("dev", "test"):
        new = fresh(part, registered, old)
        prior = original(part, registered, old)
        report = dict(fresh=new, original=prior)
        tables.setfile(OUT / (part + ".json"), report, write)
        for group, rows in new.items():
            for k, s in rows["heads"].items():
                table.append(
                    dict(
                        split=part, source="fresh_droid_" + group, head=k, **{m: s[m] for m in KEYS}
                    )
                )
        for k, rows in prior["heads"].items():
            for source, s in rows.items():
                table.append(dict(split=part, source=source, head=k, **{m: s[m] for m in KEYS}))
        print(part, "fresh", new["all"]["contrasts"]["history_minus_predictive"]["balanced"])
    tables.setfile(OUT / "scores.csv", tables.csv_text(table), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    study(write=p.parse_args().write)
