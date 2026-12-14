"""Prepare additional English keywords without exporting recordings or speaker identities.

MLCommons Multilingual Spoken Words Corpus, English (CC BY 4.0). The new evaluation
panel is the publisher's development set. The publisher's training rows provide
an optional different, supervised condition. No evaluation speaker can enter it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal.features import SpeechFeatures

from . import mswc_data as prior
from . import mswc_extra as src
from .download import digest
from .robot_data import ensure, store

WORDS = (
    *prior.WORDS,
    *"fast faster quick quickly quicker hurry rapid rapidly accelerate speed increase slow slower slowly decrease careful carefully gentle gently soft steady steadily stop wait pause start hold straight forward reverse back backwards open close lift raise drop lower push pull longer shorter near far".split(),
)
INDEX = src.source.PIN.with_name("mswc_followup.json")
DEST = prior.DEST.parent


def rows(f, m):
    ensure(m.isfile() and m.size < 1_500_000_000, "Invalid keyword index")
    with io.TextIOWrapper(f.extractfile(m), encoding="utf-8") as text:
        reader = csv.reader(text)
        ensure(next(reader) == ["LINK", "WORD", "VALID", "SPEAKER", "GENDER"], "Unexpected columns")
        yield from reader


def index(path):
    previous = set()
    exclude = set()
    mapping = {}
    archive = ("dev", "test", "train")
    dropped = {}
    with tarfile.open(path, mode="r:gz") as f:
        for part in archive:
            member = f.getmember(part + ".csv")
            lookup = {}
            groups = {}
            invalid = 0
            leak = 0
            links = set()
            for i, (link, word, valid, who, _) in enumerate(rows(f, member)):
                if word not in (prior.WORDS if part == "test" else WORDS):
                    continue
                if valid != "True":
                    invalid += 1
                    continue
                ensure(who not in ("", "NA"), "Missing group")
                if part == "train" and who in exclude:
                    leak += 1
                    continue
                if part != "train":
                    exclude.add(who)
                if part == "test":
                    previous.add(who)
                key = word + "_" + Path(link).stem + ".opus"
                ensure(key not in lookup and link not in links, "Duplicate clip")
                links.add(link)
                lookup[key] = (i, WORDS.index(word), groups.setdefault(who, len(groups)))
            mapping[part] = (lookup, groups)
            dropped[part] = dict(invalid=invalid, excluded_for_group=leak)
    v, g = mapping["dev"]
    seen = {j for who, j in g.items() if who in previous}
    ensure(
        len(mapping["test"][0]) == sum(prior.EXPECTED) and not set(mapping["train"][1]) & exclude,
        "Check splits",
    )
    ensure(
        not set(v) & set(mapping["train"][0])
        and not set(v) & set(mapping["test"][0])
        and not set(mapping["train"][0]) & set(mapping["test"][0]),
        "Shared audio link",
    )
    return {k: (mapping[k][0], dropped[k], seen if k == "dev" else set()) for k in src.PARTS}


def features(files, lookup):
    blocks = {}
    for _, path, _, _ in files[1:]:
        with tarfile.open(path, mode="r|gz") as f:
            for member in f:
                key = member.name
                if key not in lookup:
                    continue
                ensure(
                    member.isfile() and member.size <= 128_000 and key not in blocks,
                    "Invalid excerpt",
                )
                blocks[key] = f.extractfile(member).read()
        print(path.parent.name, path.name, len(blocks), flush=True)
    ensure(blocks.keys() == lookup.keys(), "Missing audio link")
    payload = list(lookup)
    convert = SpeechFeatures()
    out = []
    n = []
    zero = 0
    for i in range(0, len(payload), 128):
        decoded = [prior.decode(blocks.pop(k)) for k in payload[i : i + 128]]
        samples = np.stack([v for v, _ in decoded])
        n.extend(k for _, k in decoded)
        zero += int((np.abs(samples).max(1) == 0).sum())
        out.append(convert(torch.from_numpy(samples)).numpy())
    return np.concatenate(out), [min(n), max(n)], zero


def hashes(audio):
    return {hashlib.sha256(row.tobytes()).digest() for row in audio}


def build(root=src.source.SOURCE, dest=DEST, write=False):
    import av

    torch.set_num_threads(1)
    for part in src.PARTS:
        src.run(part, root)
    ensure(len(WORDS) == len(set(WORDS)) and prior.WORDS == WORDS[:8], "Ambiguous semantics")
    indexed = index(root / "splits.tar.gz")
    old = dest / "test.npz"
    ensure(
        digest(old) == json.loads(prior.INDEX.read_text())["pack"], "Missing previous comparison"
    )
    with np.load(old, allow_pickle=False) as f:
        seen = hashes(f["audio"])
    result = dict(
        code=digest(__file__),
        source=digest(prior.INDEX),
        words=WORDS,
        versions=dict(av=av.__version__, torch=str(torch.__version__), numpy=np.__version__),
    )
    for part, (lookup, dropped, previous) in indexed.items():
        row, label, group = np.asarray(list(lookup.values()), dtype=np.int32).T
        repeated = np.isin(group, list(previous))
        audio, bounds, zero = features(list(src.catalog(part, root)), lookup)
        ensure(audio.shape == (len(row), 64, 64) and audio.dtype == np.uint8, "Changed features")
        codes = hashes(audio)
        shared = len(seen & codes)
        seen.update(codes)
        out = dest / (part + ".npz")
        store(out, row=row, label=label, group=group, repeated=repeated, audio=audio)
        detail = dict(
            source=digest(src.pin(part)),
            pack=digest(out),
            n=len(row),
            counts=np.bincount(label, minlength=len(WORDS)).tolist(),
            groups=len(np.unique(group)),
            previous_groups=len(previous),
            previous_rows=int(repeated.sum()),
            previous_counts=np.bincount(label[repeated], minlength=len(WORDS)).tolist(),
            samples16k=bounds,
            zero=zero,
            unique=len(codes),
            shared_features=shared,
            **dropped,
        )
        result[part] = detail
        print(part, detail, flush=True)
    if write:
        ensure(not INDEX.exists(), "Already recorded")
        INDEX.write_text(json.dumps(result, indent=2) + "\n")
    ensure(json.loads(INDEX.read_text()) == json.loads(json.dumps(result)), "Conversion differs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=src.source.SOURCE)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    build(a.source, a.out, a.write)
