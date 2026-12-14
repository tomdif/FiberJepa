"""Encode the new RGB experience and verify every training source."""

from __future__ import annotations

import argparse
import hashlib

import numpy as np
import torch

from fiber.shared.parts import Parts

from . import silhouette_data as generated
from .challenge import digest
from .transcript import DOCS, check, emit, read
from .transfer import setup

PATH = DOCS / "palette.json"
HOME = DOCS / "silhouettes"
LOG = HOME / "camera.json"
GROUPS = generated.GROUPS
SIZE = generated.SIZE
FRAMES = generated.STEPS + 1


def path(j):
    return generated.CACHE / f"features_{j:03d}.npy"


def signature(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def features(j):
    arr = np.load(path(j), allow_pickle=False, mmap_mode="r")
    check(
        arr.shape == (SIZE, FRAMES, 24, 10) and arr.dtype == np.float32 and np.isfinite(arr).all(),
        "Invalid features",
    )
    return arr


def separation(data):
    # Compare unordered physical rectangle sizes. Even a reflection or a
    # rotation of a complete target body must have the same four side lengths.
    p = data["parameters"]
    sides = np.sort(p[:, :4] * p[:, 5:6], axis=1)
    target = np.sort([[120, 30, 30, 90], [72, 24, 24, 24], [48, 24, 24, 48]], axis=1)
    nearest = np.abs(sides[:, None] - target[None]).max(-1).min(0)
    check((nearest > 1e-6).all(), "Matched evaluation object")
    return nearest


def source(j):
    data = generated.validate(j)
    nearest = separation(data)
    contact = data["active"]
    return dict(
        filename=str(generated.path(j)),
        size=SIZE,
        sha256=digest(generated.path(j)),
        parameters=signature(data["parameters"]),
        actions=signature(data["commands"]),
        frames=signature(data["hashes"]),
        any_contact=int(np.count_nonzero(contact)),
        active=int(contact.sum()),
        distance=nearest.tolist(),
    )


def summarize(records):
    check(len(records) == GROUPS, "Incomplete generation")
    for key in ("frames", "features", "actions", "parameters"):
        check(len({r[key] for r in records}) == GROUPS, "Repeated batch")
    dist = np.array([r["distance"] for r in records])
    check(dist.shape == (GROUPS, 3) and dist.min() > 1e-6, "Object reuse")
    return dict(
        count=SIZE * GROUPS,
        transitions=SIZE * GROUPS * (FRAMES - 1),
        images=SIZE * GROUPS * FRAMES,
        active=sum(r["active"] for r in records),
        any_contact=sum(r["any_contact"] for r in records),
        closest=dist.min(0).tolist(),
    )


def provenance():
    items = [HOME / "experience.md", PATH]
    items.extend(
        "experiments/shared/" + k + ".py"
        for k in ("silhouette_data", "silhouette_cache", "parts_cache", "loop_sources")
    )
    items.extend("fiber/shared/" + k + ".py" for k in ("color", "parts", "interface"))
    return {str(k): digest(k) for k in items}


@torch.inference_mode()
def encode(groups, device, write):
    from .parts_cache import measure

    setup()
    encoder = Parts(read(PATH)["centers"]).eval().to(device)
    records = []
    for j in groups:
        record = source(j)
        rgb = np.load(generated.images(j), allow_pickle=False, mmap_mode="r")
        check(rgb.dtype == np.uint8 and rgb.shape == (SIZE, FRAMES, 112, 112, 3), "Expected RGB")
        check(record["frames"] == signature(generated.pixel_hash(rgb)), "Camera signature")
        # Copy the read-only pages before handing them to a tensor operation.
        raw = measure(encoder, np.array(rgb.reshape(-1, 112, 112, 3)), device)
        y = raw.reshape(SIZE, FRAMES, 24, 10)
        del rgb
        file = path(j)
        if not file.exists():
            temp = file.with_suffix(".tmp")
            with temp.open("xb") as f:
                np.save(f, y, allow_pickle=False)
            temp.rename(file)
        check(np.array_equal(features(j), y), "Cached features")
        records.append(dict(**record, features=signature(y)))
        if len(groups) < 8 or len(records) % 8 == 0:
            print(j, record["any_contact"], records[-1]["features"], flush=True)
    if write:
        check(list(groups) == list(range(GROUPS)), "Complete groups in order")
        doc = dict(
            sources=provenance(),
            summary=summarize(records),
            groups=records,
            torch=str(torch.__version__),
            device=device,
            hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        )
        emit(LOG, doc, True)
        print(doc["summary"])


def verify(raw=False, cache=False):
    doc = read(LOG)
    records = doc["groups"]
    check(
        doc["sources"] == provenance() and doc["summary"] == summarize(records), "Summary or code"
    )
    for j, r in enumerate(records):
        check(r["size"] == SIZE and r["filename"] == str(generated.path(j)), "Group")
        check(
            all(
                len(bytes.fromhex(r[k])) == 32
                for k in ("sha256", "features", "frames", "actions", "parameters")
            ),
            "Digest",
        )
        if raw:
            check(
                source(j) == {k: v for k, v in r.items() if k != "features"}, "Replay input source"
            )
        if cache:
            check(signature(features(j)) == r["features"], "Feature signature")
    return doc


def windows():
    doc = verify()
    frames = np.empty((GROUPS * SIZE, FRAMES, 24, 10), np.float32)
    u = np.zeros((GROUPS * SIZE, FRAMES - 1, 5), np.float32)
    for j, r in enumerate(doc["groups"]):
        y = features(j)
        with np.load(generated.path(j), allow_pickle=False) as f:
            requests = f["commands"]
        check(signature(y) == r["features"] and signature(requests) == r["actions"], "Window")
        subset = slice(j * SIZE, (j + 1) * SIZE)
        frames[subset] = y
        u[subset, :, :2] = requests
    return frames, u


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("encode", "verify", "raw", "cache"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--write", action="store_true")
    p.add_argument("--groups", type=int, nargs="+", choices=range(GROUPS), default=range(GROUPS))
    a = p.parse_args()
    if a.mode == "encode":
        encode(a.groups, a.device, a.write)
    else:
        check(not a.write, "Cannot replace a ledger")
        print(verify(a.mode == "raw", a.mode == "cache")["summary"])
