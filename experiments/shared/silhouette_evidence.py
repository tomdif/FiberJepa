"""Verify the exact published arrays independently of host floating-point resampling.

Optional resampling reports numerical differences. It never replaces the stored
inputs, their SHA-256 verification or the original bit-exact production check.
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

from . import silhouette_cache as cache
from . import silhouette_data as practice
from .challenge import digest
from .transcript import check, emit, inventory, read


def check_saved(path, record, bundle):
    key = str(path)
    check(
        key == record["filename"] and digest(path) == bundle[key]["sha256"] == record["sha256"],
        "Archive digest",
    )
    with np.load(path, allow_pickle=False) as raw:
        sample = dict(raw)
    for name, field in [
        ("commands", "actions"),
        ("parameters", "parameters"),
        ("hashes", "frames"),
    ]:
        check(cache.signature(sample[name]) == record[field], "Array identity")
    c = sample["active"]
    check(
        int(c.sum()) == record["active"] and np.count_nonzero(c) == record["any_contact"],
        "Contact count",
    )
    check(np.array_equal(cache.separation(sample), record["distance"]), "Geometry check")
    return sample


def saved():
    registry = inventory("unified-silhouettes-training")
    records = cache.verify()["groups"]
    check({row["filename"] for row in records} == set(registry), "Unexpected archive file")
    return records, registry


def compare(records, registry, resample):
    peak = Counter()
    changes = Counter()
    for j, record in enumerate(records):
        sample = check_saved(practice.path(j), record, registry)
        if not resample:
            continue
        expected = practice.batch(j)
        for k, x in expected.items():
            y = sample[k]
            check(x.dtype == y.dtype and x.shape == y.shape, "Resample layout")
            changes[k] += int(np.count_nonzero(x != y))
            peak[k] = max(peak[k], float(np.max(np.abs(x - y))))
    if resample:
        print("Changed scalar entries", dict(changes))
        print("Maximum absolute differences", dict(peak))
        check(not changes["commands"] and not changes["seeds"], "Different seeds or commands")
    return peak


def render(groups, records, registry, save):
    from .transfer import PUSH, pool, setup

    setup()
    signatures = []
    with pool(PUSH, 1) as envs:
        for j in groups:
            sample = check_saved(practice.path(j), records[j], registry)
            frames, active = practice.render(envs[0], sample)
            check(np.array_equal(active, sample["active"]), "Contact flags")
            check(np.array_equal(practice.pixel_hash(frames), sample["hashes"]), "Pixels")
            if save:
                path = practice.images(j)
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    with path.open("xb") as f:
                        np.save(f, frames, allow_pickle=False)
                check(
                    np.array_equal(np.load(path, mmap_mode="r", allow_pickle=False), frames),
                    "Cached camera",
                )
            signatures.append(
                dict(
                    group=j,
                    frames=cache.signature(practice.pixel_hash(frames)),
                    contacts=cache.signature(active),
                )
            )
            print("replayed", j, len(frames), flush=True)
    return signatures


def receipt(rows):
    import platform
    from importlib.metadata import version

    return dict(
        camera=digest(cache.LOG),
        machine=platform.machine(),
        os=platform.system(),
        packages={k: version(k) for k in ("numpy", "pymunk", "torch", "pygame")},
        receipts=rows,
    )


def verify_receipt():
    data = read(cache.HOME / "independent.json")
    records = cache.verify()["groups"]
    check(digest(cache.LOG) == data["camera"], "Camera digest")
    for j, (r, s) in enumerate(zip(records, data["receipts"], strict=True)):
        check(
            s["group"] == j
            and s["frames"] == r["frames"]
            and len(bytes.fromhex(s["contacts"])) == 32,
            "Replay identity",
        )
    print(len(records), "exact groups", data["packages"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "resample", "replay", "receipt"))
    parser.add_argument("--groups", type=int, nargs="+", choices=range(practice.GROUPS))
    parser.add_argument("--save-rgb", action="store_true")
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    check(not a.write or (a.mode == "replay" and not a.groups), "Recording requires a full replay")
    if a.mode == "receipt":
        verify_receipt()
        raise SystemExit(0)
    records, registry = saved()
    if a.mode == "replay":
        rows = render(a.groups or range(practice.GROUPS), records, registry, a.save_rgb)
        if a.write:
            emit(cache.HOME / "independent.json", receipt(rows), True)
            verify_receipt()
    else:
        check(not a.groups and not a.save_rgb, "Replay options require a replay")
        compare(records, registry, a.mode == "resample")
        print("Exact archive verified", len(records), read(cache.LOG)["summary"])
