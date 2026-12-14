"""Audit sentence and episode overlap before training. Publish counts and hashes only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import audit, bridge_data, droid_words, spoken_data
from .download import digest
from .robot_data import ensure

INDEX = audit.PAPER / "bridge_overlap.json"


def strings(x):
    result = [droid_words.normalize((row[row != 0] - 1).tobytes().decode("utf8")) for row in x]
    ensure(len(set(result)) == len(result) and "" not in result, "Invalid gallery")
    return result


def flags(values, known):
    return np.asarray([s in known for s in values], bool)


def describe(values, ids, prior, known):
    familiar = flags(values, known)
    old = flags(values, prior)
    vocabulary = set(w for t in known for w in t.split())
    common = np.asarray([all(w in vocabulary for w in t.split()) for t in values], bool)
    unseen = ~(old | familiar)
    return dict(
        gallery=len(values),
        in_prior=int(old.sum()),
        in_bridge=int(familiar.sum()),
        novel=int(unseen.sum()),
        novel_familiar_words=int((unseen & common).sum()),
        linked_novel=int(unseen[ids].sum()),
        flags=hashlib.sha256(np.stack([old, familiar, common]).tobytes()).hexdigest(),
    )


def check(a):
    index = audit.record(bridge_data.INDEX)
    data = {}
    sessions = set()
    episodes = set()
    for part in bridge_data.PARTS:
        f = a.root / part / "clips.npz"
        spec = index[part]
        ensure(digest(f) == spec["files"]["clips.npz"], "Clip file changed")
        d = data[part] = audit.arrays(f)
        ensure(not sessions.intersection(d["session"]), "Repeated recording session")
        ensure(not episodes.intersection(d["episode"]), "Repeated episode")
        sessions.update(d["session"])
        episodes.update(d["episode"])
        ensure(len(set(d["episode"])) == len(d["episode"]) == spec["videos"], "Duplicate")
    ensure(len(episodes) == index["source"]["retained"], "Missing recordings")
    train = strings(data["train"]["text"])
    labels = set(train)
    _, prior = droid_words.earlier(a.captions)
    record = dict(
        bridge=digest(bridge_data.INDEX),
        droid=digest(droid_words.INDEX),
        spoken=digest(spoken_data.INDEX),
        sessions=len(sessions),
        bridge_training_in_prior=len(labels & prior),
        checker=digest(Path(__file__)),
    )
    for part in droid_words.SPLITS:
        d = droid_words.load(part, a.droid)
        words = strings(d["text"])
        ensure(np.array_equal(flags(words, prior), d["seen_text"]), "Changed DROID overlap")
        record["droid_" + part] = describe(words, np.nonzero(d["links"])[1], prior, labels)
        x = data[part]
        words = strings(x["text"])
        ensure(np.array_equal(flags(words, labels)[x["label"]], x["familiar"]), "Familiar label")
        record["bridge_" + part] = describe(words, x["label"], prior, labels)
    if a.record:
        with INDEX.open("x") as f:
            f.write(json.dumps(record, indent=2) + "\n")
    ensure(audit.record(INDEX) == record, "Text overlap changed")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=bridge_data.ROOT)
    p.add_argument("--droid", type=Path, default=droid_words.ROOT)
    p.add_argument("--captions", type=Path, default=spoken_data.ROOT)
    p.add_argument("--record", action="store_true")
    check(p.parse_args())
