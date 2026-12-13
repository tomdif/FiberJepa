"""Auditable separation of recorded simulator outcomes and ranking inputs."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.decision.source import HOME
from experiments.transfer.records import require, sha

VERSION = "D-JEPA-supervision-v1.5"
DATA = "de2ade9b6c48e974f7f05681ae233c874244c702e239320b284ca2f9e73abb74"
SOURCE = "d08304942e98542d7fc1d3c0da2f0c68f439114a0dfe9125ed0802a18f64699b"
DOC = Path("benchmarks/decision/road")
RUN = Path("results/road")
SIZES = dict(fit=200, calibration=50, test=200)
OBSERVED = (
    "score",
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "time_to_collision_within_bound",
    "ego_progress",
    "comfort",
    "driving_direction_compliance",
)
FIELDS = dict(
    candidate_id=(),
    trajectory=(8, 3),
    native_score=(),
    predicted_factors=(6,),
    query_feature=(256,),
)
ARCHIVE = VERSION + "/driving/"
K = 32


def upstream(root=HOME):
    """Only import the pinned tree, with no installed package substitution."""
    src = (root / "D-JEPA/src").resolve()
    h = hashlib.sha256()
    for p in sorted(src.glob("djepa/**/*.py")):
        h.update(str(p.relative_to(src)).encode() + bytes.fromhex(sha(p)))
    require(h.hexdigest() == SOURCE, "D-JEPA source tree")
    sys.path.insert(0, str(src))
    try:
        from djepa.driving import learn, risk, score
    finally:
        sys.path.pop(0)
    for module in (learn, risk, score):
        require(Path(module.__file__).resolve().is_relative_to(src), "Foreign imports")
    return learn, risk, score


def group(name):
    return re.sub(r"_\d{5}_\d{5}$", "", name)


def split(rows):
    seen = {}
    sources = {}
    for r in rows:
        token = r["token"]
        owner = group(r["log_name"])
        role = r["role"]
        require(
            role in SIZES and re.fullmatch("[0-9a-f]{16}", token) and token not in seen,
            "Scene identity",
        )
        require(sources.setdefault(owner, role) == role, "Cross-split log")
        seen[token] = (owner, role)
    return seen


def rows(z, subpath):
    return list(csv.DictReader(io.StringIO(z.read(ARCHIVE + subpath).decode())))


@contextmanager
def archive(root=HOME):
    path = root / (VERSION + ".zip")
    require(sha(path) == DATA, "Wrong archive")
    with zipfile.ZipFile(path) as z:
        require(len(set(z.namelist())) == len(z.namelist()), "Duplicate archive member")
        common = rows(z, "fit/manifest.csv")
        seen = split(common)
        require(len(seen) == sum(SIZES.values()), "Manifest count")
        used = set()
        for role, n in SIZES.items():
            require(rows(z, role + "/manifest.csv") == common, "Split manifest changed")
            subset = rows(z, role + "/processed_manifest.csv")
            require(len(subset) == n, "Split size")
            for r in subset:
                k = r["token"]
                require(
                    r["role"] == role and seen[k] == (group(r["log_name"]), role) and k not in used,
                    "Repeated scene",
                )
                used.add(k)
        require(used == set(seen), "Incomplete archive")
        yield z


@dataclass(frozen=True)
class Bank:
    role: str
    tokens: tuple[str, ...]
    groups: tuple[str, ...]
    raw: dict[str, np.ndarray]
    hashes: tuple[str, ...]

    def one(self, i):
        return {k: v[i] for k, v in self.raw.items()}

    def subset(self, index):
        return Bank(
            self.role,
            tuple(self.tokens[i] for i in index),
            tuple(self.groups[i] for i in index),
            {k: v[index] for k, v in self.raw.items()},
            tuple(self.hashes[i] for i in index),
        )


def validate(prediction):
    require(set(prediction) == set(FIELDS), "Input keys")
    for k, shape in FIELDS.items():
        a = prediction[k]
        require(a.shape == (K, *shape) and np.isfinite(a).all(), "Input array")
        if k == "candidate_id":
            require(
                np.issubdtype(a.dtype, np.integer) and np.array_equal(a, np.arange(K)),
                "Candidate order",
            )
        else:
            require(a.dtype == np.float32, "Prediction dtype")


def inputs(z, role):
    require(role in SIZES, "Role")
    samples = rows(z, role + "/processed_manifest.csv")
    data = []
    hashes = []
    for row in samples:
        p = z.read(ARCHIVE + role + "/predictions/" + row["token"] + ".npz")
        hashes.append(hashlib.sha256(p).hexdigest())
        with np.load(io.BytesIO(p), allow_pickle=False) as f:
            prediction = dict(f)
        validate(prediction)
        data.append(prediction)
    return Bank(
        role,
        tuple(r["token"] for r in samples),
        tuple(group(r["log_name"]) for r in samples),
        {k: np.stack([d[k] for d in data]) for k in FIELDS},
        tuple(hashes),
    )


def training_cache(z, folder):
    """The upstream training code expects a directory. Never copy test labels or summary."""
    for role in ("fit", "calibration"):
        records = rows(z, role + "/processed_manifest.csv")
        names = [
            "processed_manifest.csv",
            "manifest.csv",
            "provenance.json",
            "config.json",
            "summary.json",
        ]
        names += [
            f"{d}/{r['token']}.{ext}"
            for r in records
            for d, ext in (("predictions", "npz"), ("labels", "json"))
        ]
        for name in names:
            path = folder / role / name
            content = z.read(ARCHIVE + role + "/" + name)
            if path.exists():
                require(path.read_bytes() == content, "Different cache")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(content)


def labels(z, bank, *, held_out=False):
    require((bank.role == "test") == held_out and bank.role in SIZES, "Outcome role")
    matrices = []
    for name, digest in zip(bank.tokens, bank.hashes, strict=True):
        d = json.loads(z.read(ARCHIVE + bank.role + "/labels/" + name + ".json"))
        require(
            (d["role"], d["token"], d["prediction_sha256"]) == (bank.role, name, digest),
            "Label mismatch",
        )
        require([v["candidate_id"] for v in d["labels"]] == list(range(K)), "Label order")
        matrices.append([[v[c] for c in OBSERVED] for v in d["labels"]])
    y = np.asarray(matrices, dtype=np.float64)
    require(np.isfinite(y).all() and (y >= 0).all() and (y <= 1).all(), "Outcome range")
    return y


def joint(a, b):
    require(a.role == "fit" and b.role == "calibration", "Only development records")
    return Bank(
        "development",
        a.tokens + b.tokens,
        a.groups + b.groups,
        {k: np.concatenate([a.raw[k], b.raw[k]]) for k in FIELDS},
        a.hashes + b.hashes,
    )
