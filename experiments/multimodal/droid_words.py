"""Exact-identifier joins between the existing DROID clips and later language annotations.

Raw descriptions, personnel identifiers and scene identifiers stay local. The public
record identifies only gallery membership, overlap counts and numeric checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import audit, download, droid_data, spoken_data, streams
from .robot_data import ensure, store

REVISION = "bcb840c3b496533e0adf548a54b51f2f00057837"
ANNOTATION = "droid_language_annotations.json"
URL = f"https://huggingface.co/KarlP/droid/resolve/{REVISION}/{ANNOTATION}"
SHA = "7e99afa1b23f4773dea6a065e020cb02f2bdb60a2183c5cbead6071007a1c473"
SIZE = 21310755
INDEX = audit.PAPER / "droid_words.json"
ROOT = Path("scratch/droid_words")
SPLITS = ("dev", "test")
KEYS = ("episode", "scene", "seen_scene", "links", "seen_text", "train_annotation")


def normalize(text):
    return " ".join(re.findall("[a-z0-9]+", text.lower()))


def metadata(corpus, root):
    """Repeat the original file selection, restricting to the accepted video rows."""
    groups = droid_data.groups(root)
    result = {}
    seen = set()
    for part in ("train", *SPLITS):
        starts = audit.record(streams.DATA / "droid" / "index.json")[part]["starts"]
        paths = dict(groups[part])
        records = []
        for i, _ in starts:
            item = None
            for path in sorted(paths[i].glob("*.json")):
                m = audit.record(path)
                if "left_mp4_path" in m:
                    item = m
                    break
            ensure(item is not None and "right_mp4_path" in item, "Missing metadata")
            key = item["uuid"]
            ensure(key not in seen, "Repeated demonstration")
            seen.add(key)
            scene = (item["lab"], item["scene_id"])
            lines = corpus.get(key, {})
            if lines:
                ensure(
                    set(lines) == {f"language_instruction{k}" for k in (1, 2, 3)},
                    "Unexpected annotation count",
                )
            words = sorted({normalize(s) for s in lines.values()})
            ensure("" not in words and type(item["success"]) is bool, "Invalid annotation")
            records.append((i, scene, words, item["success"]))
        result[part] = records
    return result


def earlier(captions):
    """Record exact prior text exposure without inspecting any retrieval outcomes."""
    result = set()
    for k in ("speech", "libero"):
        labels = audit.record(streams.DATA / k / "labels.json")
        keys = audit.record(streams.DATA / k / "index.json")["train"].get(
            "classes", range(len(labels))
        )
        result.update(normalize(labels[i]) for i in keys)
    prior = set(result)
    p = captions / "train" / "text.npy"
    sha = audit.record(spoken_data.INDEX)["splits"]["train"]["files"]["text.npy"]
    ensure(download.digest(p) == sha, "Different caption training text")
    for row in np.load(p, mmap_mode="r", allow_pickle=False):
        prior.add(normalize((row[row != 0] - 1).tobytes().decode("utf8")))
    return result, prior


def identity(data):
    sha = hashlib.sha256()
    for k in KEYS:
        a = data[k]
        sha.update(str((k, a.shape, a.dtype.str)).encode())
        sha.update(np.ascontiguousarray(a))
    return sha.hexdigest()


def design(rows, training, base, prior):
    """One positive per distinct clip and normalized sentence, including repeated wording."""
    unique = sorted({v for _, _, words, _ in rows for v in words})
    index = {s: j for j, s in enumerate(unique)}
    old = {s for _, _, words, _ in training for s in words}
    old_scenes = {scene for _, scene, _, _ in training}
    codes = {}
    scene = np.array([codes.setdefault(x, len(codes)) for _, x, _, _ in rows], dtype="<i4")
    links = np.zeros((len(rows), len(unique)), dtype=bool)
    for j, (_, _, words, _) in enumerate(rows):
        for text in words:
            links[j, index[text]] = True
    annotated = links.any(1)
    ensure(links.any(0).all() and len(unique) >= 10 and len(rows) >= 10, "Incomplete gallery")
    result = dict(
        episode=np.array([i for i, *_ in rows], dtype="<i8"),
        scene=scene,
        seen_scene=np.array([x in old_scenes for _, x, _, _ in rows]),
        links=links,
        seen_text=np.array([s in prior for s in unique]),
        train_annotation=np.array([s in old for s in unique]),
    )
    summary = dict(
        videos=len(rows),
        annotated=int(annotated.sum()),
        sentences=len(unique),
        links=int(links.sum()),
        scenes=len(codes),
        annotated_scenes=len(set(scene[annotated])),
        per_video={str(k): v for k, v in sorted(Counter(links.sum(1).tolist()).items())},
        multiple_videos=int((links.sum(0) > 1).sum()),
        missing_unsuccessful=sum(1 for _, _, words, ok in rows if not words and not ok),
        missing_successful=sum(1 for _, _, words, ok in rows if not words and ok),
        earlier_labels=sum(s in base for s in unique),
        earlier_text=int(result["seen_text"].sum()),
        earlier_annotation=int(result["train_annotation"].sum()),
        seen_scene=int(result["seen_scene"].sum()),
        new_annotated=int((annotated & ~result["seen_scene"]).sum()),
        keys=identity(result),
    )
    return {**result, "text": spoken_data.encode(unique)}, summary


def prepare(a):
    download.fetch((URL, a.source, SIZE, SHA), not a.download)
    corpus = audit.record(a.source)
    ensure(len(corpus) == 75144, "Annotation release")
    parts = metadata(corpus, a.data)
    base, prior = earlier(a.captions)
    result = dict(
        url=URL, sha256=SHA, episodes=droid_data.SHA256, spoken=download.digest(spoken_data.INDEX)
    )
    for part in SPLITS:
        data, meta = design(parts[part], parts["train"], base, prior)
        file = a.root / (part + ".npz")
        store(file, **data)
        result[part] = dict(meta, source=audit.pack_hash("droid", part), pack=download.digest(file))
        print(part, meta, flush=True)
    if a.record:
        with INDEX.open("x") as out:
            out.write(json.dumps(result, indent=2) + "\n")
    ensure(audit.record(INDEX) == result, "Label membership changed")


def load(part, root=ROOT):
    ensure(part in SPLITS, "Only evaluation data are available")
    file = root / (part + ".npz")
    meta = audit.record(INDEX)[part]
    ensure(download.digest(file) == meta["pack"], "Different annotations")
    d = audit.arrays(file)
    ensure(identity(d) == meta["keys"], "Gallery changed")
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/hjepa/droid"))
    p.add_argument("--source", type=Path, default=Path("sources") / ANNOTATION)
    p.add_argument("--captions", type=Path, default=spoken_data.ROOT)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--record", action="store_true")
    p.add_argument("--download", action="store_true")
    prepare(p.parse_args())
