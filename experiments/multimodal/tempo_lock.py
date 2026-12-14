"""Commit the clock, language and composition tests before observing the new movements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..packing import kinetic
from ..packing import protocol as p
from . import tempo_capture as data
from . import tempo_phrases as phrases
from . import tempo_rate as rate
from . import tempo_request as language
from . import tempo_sensors as sensors
from . import tempo_words as words


def source_files():
    kinetic_meta = Path("benchmarks/packing/kinetic.json")
    prev = json.loads(kinetic_meta.read_text())["files"]
    p.check(all(p.digest(k) == h for k, h in prev.items()), "Motor sources changed")
    sources = [kinetic_meta, *map(Path, prev)]
    for folder, names in [
        ("experiments/packing", "protocol cameras press transport control chunk"),
        (
            "experiments/multimodal",
            "modifier_data modifier_phrases modifier_balance modifier_fresh narration_data",
        ),
        (
            "experiments/multimodal",
            "tempo_capture tempo_detail tempo_sensors tempo_words tempo_phrases tempo_rate tempo_request tempo_lock tempo_scoring",
        ),
        ("fiber/multi", "policy"),
        ("fiberjepa", "tempo rate request steering predictive"),
    ]:
        sources.extend(Path(folder) / (s + ".py") for s in names.split())
    return sorted(set(sources))


def files():
    for split in ("teach", "check"):
        for i in range(data.SPLITS[split][0]):
            path = data.file(split, i)
            yield path
            yield path.with_suffix(".json")
        for root in (sensors.ROOT, data.ROOT / "detail", words.ROOT, words.TOKENS):
            yield root / (split + ".npz")
        yield words.ROOT / (split + ".json")
    for seed in rate.SEEDS:
        for root, arms, fn in [
            (rate.ROOT, rate.ARMS, rate.filename),
            (language.ROOT, language.ARMS, language.name),
        ]:
            for a in arms:
                yield rate.MODEL / (fn(a, seed) + ".pt")
                yield root / (fn(a, seed) + ".npz")


def spec():
    p.check(p.digest(kinetic.SYSTEM) == kinetic.SHA, "Wrong shared system")
    pairs = phrases.pairs()
    marker = json.dumps(pairs, ensure_ascii=True).encode("ascii")
    p.check(len(pairs) == 672 and len(phrases.FAMILIES) == 24, "Phrase counts")
    p.check(all(k == j % 7 for j, (_, k) in enumerate(pairs)), "Order")
    return dict(
        checkpoint=kinetic.SHA,
        code={str(path): p.digest(path) for path in source_files()},
        assets={str(path): p.digest(path) for path in files()},
        starts=data.seeds(),
        voices=list(map(list, phrases.VOICES)),
        phrases=p.key(np.frombuffer(marker, dtype=np.uint8)),
        rate=list(rate.ARMS),
        language=list(language.ARMS),
        seeds=list(rate.SEEDS),
        seen=list(data.SEEN),
        missing=[1, 5],
        primary=dict(
            base_cue="paired",
            spoken=[0, 4],
            video=[2, 3],
            scored=[0, 1, 4, 5],
            readout="complete",
            donor="turn",
            recipient="new",
            offset=0,
            first="detail video_local",
            second="uncorrected video_local",
            combination="sum",
            endpoint_mm=5,
            units=["donor and recipient pair", "phrase family"],
            draws=20000,
            seed=761403,
        ),
        secondary=[
            "separate minus complete, paired spoken requests 1 and 5",
            "detail versus uncorrected patches, turn video 1 and 5",
            "four-condition composition with no example or reversed example",
            "single input controls and local or memory ablations",
        ],
    )


def verify():
    d = json.loads(data.LOCK.read_text())
    p.check(d == spec(), "Registration or input mismatch")
    return p.digest(data.LOCK)


def seal():
    p.check(not data.LOCK.exists(), "Already registered")
    for split in ("new", "turn"):
        p.check(not data.file(split, 0).parent.exists(), "Test reaches already exist")
        for root in (sensors.ROOT, data.ROOT / "detail"):
            p.check(not (root / (split + ".npz")).exists(), "Test motion cache exists")
    for split in ("paired", "previous"):
        words.words(split)
        for root in (words.ROOT, words.TOKENS):
            p.check(not (root / (split + ".npz")).exists(), "Test words already processed")
    torch.set_num_threads(1)
    for split in ("teach", "check"):
        for j in range(data.SPLITS[split][0]):
            sensors.verify(split, j)
        words.read(split)
        rate.recordings(split)
    for s in rate.SEEDS:
        for a in rate.ARMS:
            rate.load(a, s)
        for a in language.ARMS:
            language.load(a, s)
    doc = spec()
    with data.LOCK.open("x") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--seal", action="store_true")
    if q.parse_args().seal:
        seal()
    print(verify())
