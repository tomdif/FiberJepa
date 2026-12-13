"""Reconstruct the registered Tempo study with NumPy and standard Python.

By default, verify the compact records and archive manifest hashes. With
--traces, read every saved state, recompute grades and check the shared
inputs, random streams, sensors and exact prefixes of all continuations.
Use experiments.tempo.run replay for the separate simulator-state audit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from experiments.contour.analyze import MANIFESTS, OBSERVATIONS, perception
from experiments.contour.analyze import registry as parent
from experiments.replication.analyze import HASH, rows
from experiments.replication.design import COUNT
from experiments.transfer.design import SEEDS, STEPS, Body
from experiments.transfer.records import read, require, sha

from .design import ARMS, CAPS, EXTRA, GROUPS, LOCK, ROOT, index, label, load
from .statistics import describe, grade

REGISTERED = "7ee4e2642925a766b4216f32486e3faa7738619a4e3035649592d4498fc14982"
ALL = (*ARMS, *EXTRA)
HEADER = ["pair", "task", "seed", *[f"{a}_{k}" for a in ALL for k in ("entry", "hold")]]
RUN = ["cell", "begin_utc", "end_utc", "receipt_sha256", "trajectory_sha256"]
SHARED = [
    "pair",
    "raw_start",
    "raw_goal",
    "rng_before",
    "rng_after",
    "rng_end",
    "processed_start",
    "processed_goal",
    "matrix",
    "fallback",
]
FILES = ("outcomes.csv", "sensors.csv", "receipts.csv", "inputs.csv", "runtime.json")


def registry():
    """Check the whole history of the design and the released model and practice identities."""
    parent()
    require(sha(LOCK) == REGISTERED, "Changed Tempo registration")
    frozen = read(LOCK)
    when = datetime.fromisoformat(frozen.pop("utc"))
    models = frozen.pop("models")
    data = frozen.pop("data")
    require(frozen == index(), "Changed study design, source or cases")
    meta = read(MANIFESTS / "tempo-models.json")["files"]
    require(set(meta) == set(models), "Different set of checkpoints")
    for path, item in models.items():
        require(item["sha256"] == meta[path]["sha256"], path)
    practice = read(MANIFESTS / "tempo-practice.json")["files"]
    for name, digest in data.items():
        path = (
            "data/contour/saturated/play.json"
            if name == "saturated"
            else f"data/tempo/{name}/practice.json"
        )
        require(practice[path]["sha256"] == digest, path)
    return when


def archives():
    files = {}
    for seed in SEEDS:
        expected = {
            f"results/tempo/{label(j, arm, seed)}/{name}"
            for j, arm, name in itertools.product(
                range(GROUPS), ALL, ("trajectory.npz", "receipt.json")
            )
        }
        manifest = read(MANIFESTS / f"tempo-runs-{seed}.json")["files"]
        require(set(manifest) == expected, f"Records for seed {seed}")
        files.update(manifest)
    return files


def validate_trace(arm, data):
    extended = arm in EXTRA
    n = CAPS[-1] if extended else STEPS
    shapes = dict(
        actions=(n, 2),
        pusher=(n, 2),
        velocity=(n, 2),
        pose=(n, 3),
        observation=(n, 6),
        brake=(n,),
        goal=(6,),
        matrix=(3, 3),
        estimated=(),
    )
    shapes["override" if extended else "cost"] = (n,)
    if arm != "legacy":
        shapes["geometry"] = (11,)
    require(set(shapes) == set(data), f"Unexpected trace keys for {arm}")
    for k, tail in shapes.items():
        a = data[k]
        require(a.shape == (COUNT, *tail) and np.isfinite(a).all(), f"{arm} invalid {k}")
        expected = "b" if k in ("brake", "estimated", "override") else "f"
        require(a.dtype.kind == expected, f"{arm} dtype for {k}")
    require(np.abs(data["actions"]).max() <= 1.0, "Command out of range")


def prefix(arm, old, new):
    _, keep, corner = EXTRA[arm]
    for k in ("actions", "pusher", "velocity", "pose", "observation", "brake"):
        require(np.array_equal(old[k][:, :keep], new[k][:, :keep]), f"{arm} prefix changed in {k}")
    require(not new["override"][:, :keep].any(), "Override during shared prefix")
    require(corner or not new["override"].any(), "Unexpected override")


def from_trace(folder, arm, cases, body):
    receipt = folder / "receipt.json"
    path = folder / "trajectory.npz"
    record = read(receipt)
    name = folder.name
    require(record["key"] == name and record["registry"] == REGISTERED, name)
    require(record["trajectory"] == sha(path) and record["replay"] is True, name)
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    validate_trace(arm, data)
    first, hold = grade(cases, body, data["pose"])
    require(
        record["outcome"]
        == dict(first=first.tolist(), hold=hold.tolist(), solved=int((hold > 0).sum())),
        f"Grade changed at {name}",
    )
    row = [name, record["begin"], record["finish"], sha(receipt), record["trajectory"]]
    return record, data, row, np.stack([first, hold], axis=1)


def shared_values(shared, record, data, arm):
    raw = record["raw"]
    processed = record["processed"]
    fields = (
        ("rng_before", "rng_after", "rng_end")
        if arm in EXTRA
        else ("start", "goal", "rng_before", "rng_after")
    )
    require(set(raw) == set(fields), "Missing input or RNG digest")
    for k in fields:
        require(shared.setdefault(k, raw[k]) == raw[k], f"{arm} different {k}")
    require(shared.setdefault("processed", processed) == processed, f"{arm} different alignment")
    key = "old" if arm == "legacy" else "new"
    obs = {
        key: np.stack([data["observation"][:, 0], data["goal"]], axis=1),
        "matrix": data["matrix"],
        "ok": data["estimated"],
    }
    if arm != "legacy":
        obs["geometry"] = data["geometry"]
    for k, v in obs.items():
        require(np.array_equal(shared.setdefault(k, v), v), f"{arm} changed {k}")


def tabulate(root, settings, tasks):
    expected = {label(j, a, s) for j, a, s in itertools.product(range(GROUPS), ALL, SEEDS)}
    require(expected == {d.name for d in root.iterdir() if d.is_dir()}, "Extra or missing cells")
    files = {k: io.StringIO() for k in FILES}
    scores, sensors, runs, inputs = [csv.writer(files[k], lineterminator="\n") for k in FILES[:-1]]
    scores.writerow(HEADER)
    sensors.writerow(OBSERVATIONS)
    runs.writerow(RUN)
    inputs.writerow(SHARED)
    runtime = None
    for j, s in enumerate(settings):
        body = Body(**s["body"])
        shared = {}
        outcomes = np.empty((COUNT, len(SEEDS), len(ALL), 2), dtype=int)
        for i, seed in enumerate(SEEDS):
            bases = {}
            for m, arm in enumerate(ALL):
                folder = root / label(j, arm, seed)
                record, data, row, values = from_trace(folder, arm, tasks[j], body)
                runs.writerow(row)
                outcomes[:, i, m] = values
                if runtime is None:
                    runtime = record["runtime"]
                require(record["runtime"] == runtime, "Runtime changed during comparison")
                shared_values(shared, record, data, arm)
                if arm in ("contour", "tempo"):
                    bases[arm] = data
                if arm in EXTRA:
                    prefix(arm, bases[EXTRA[arm][0]], data)
        p = shared["processed"]
        inputs.writerow(
            [
                j,
                *[shared[k] for k in ("start", "goal", "rng_before", "rng_after", "rng_end")],
                *[p[k] for k in ("start", "goal", "matrix", "fallback")],
            ]
        )
        for t in range(COUNT):
            sensors.writerow(
                [
                    j,
                    t,
                    int(shared["ok"][t]),
                    *[format(float(x), ".17g") for x in shared["matrix"][t].ravel()],
                    *[
                        format(float(x), ".9g")
                        for k in ("old", "new", "geometry")
                        for x in shared[k][t].ravel()
                    ],
                ]
            )
            for i, seed in enumerate(SEEDS):
                scores.writerow([j, t, seed, *outcomes[t, i].ravel()])
        if (j + 1) % 20 == 0:
            print("Regraded and checked paired records through group", j + 1, flush=True)
    files["runtime.json"].write(json.dumps(runtime, indent=2, sort_keys=True) + "\n")
    return {k: v.getvalue() for k, v in files.items()}


def decode(tables):
    score = rows(tables["outcomes.csv"], HEADER)
    sensors = rows(tables["sensors.csv"], OBSERVATIONS)
    dims = (GROUPS, COUNT)
    result = np.empty((*dims, len(SEEDS), len(ALL), 2), dtype=np.int32)
    fits = np.empty(dims, dtype=bool)
    matrices = np.empty((*dims, 3, 3), dtype="<f8")
    z = np.empty((*dims, 2, 2, 6), dtype=np.float32)
    boxes = np.empty((*dims, 11), dtype=np.float32)
    for j, t in itertools.product(range(GROUPS), range(COUNT)):
        r = next(sensors)
        require(
            len(r) == len(OBSERVATIONS) and r[:2] == [str(j), str(t)] and r[2] in ("0", "1"),
            "Observation order",
        )
        fits[j, t] = r[2] == "1"
        matrices[j, t] = np.array(r[3:12], dtype=float).reshape(3, 3)
        z[j, t] = np.array(r[12:36], dtype=np.float32).reshape(2, 2, 6)
        boxes[j, t] = r[36:]
        for i, seed in enumerate(SEEDS):
            row = next(score)
            require(
                len(row) == len(HEADER) and row[:3] == [str(j), str(t), str(seed)], "Outcome order"
            )
            result[j, t, i] = np.array(row[3:], dtype=np.int32).reshape(len(ALL), 2)
    require(next(sensors, None) is None and next(score, None) is None, "Extra records")
    require(all(np.isfinite(a).all() for a in (matrices, z, boxes)), "Invalid sensor")
    require((boxes[..., [4, 5, 8, 9]] > 0).all() and (boxes[..., 10] >= 0).all(), "Invalid box")
    require(
        np.allclose(z[:, :, 1, 1, 4:], boxes[..., :2], atol=1e-5), "Shape and goal axis disagree"
    )
    return result, z, boxes, matrices, fits


def provenance(tables, when, matrices, fits, manifest):
    inputs = rows(tables["inputs.csv"], SHARED)
    digests = []
    for j in range(GROUPS):
        r = next(inputs)
        require(len(r) == len(SHARED) and r[0] == str(j), "Input order")
        require(all(HASH.fullmatch(k) for k in r[1:9]), "Malformed input hash")
        require(hashlib.sha256(matrices[j].tobytes()).hexdigest() == r[8], "Matrix mismatch")
        require(int(r[9]) == int((~fits[j]).sum()), "Calibration fallback count")
        digests.append(r[1:8])
    require(next(inputs, None) is None, "Extra inputs")
    require(
        all(len(set(col)) == GROUPS for col in zip(*digests, strict=True)),
        "Repeated images or random stream",
    )
    ledger = rows(tables["receipts.csv"], RUN)
    pairs = set()
    stamps = []
    for j, seed, arm in itertools.product(range(GROUPS), SEEDS, ALL):
        row = next(ledger)
        tag = label(j, arm, seed)
        require(len(row) == len(RUN) and row[0] == tag, "Receipt order")
        begin = datetime.fromisoformat(row[1])
        end = datetime.fromisoformat(row[2])
        require(when < begin <= end, f"{tag} timestamps")
        stamps.append((begin, end))
        require(all(HASH.fullmatch(v) for v in row[3:]), "Malformed file hash")
        require(row[3] not in pairs, "Duplicate receipt")
        pairs.add(row[3])
        if manifest is not None:
            for name, digest in zip(("receipt.json", "trajectory.npz"), row[3:], strict=True):
                require(
                    manifest[f"results/tempo/{tag}/{name}"]["sha256"] == digest, f"{tag} {name}"
                )
    require(next(ledger, None) is None, "Extra receipts")
    environment = json.loads(tables["runtime.json"])
    require(
        set(environment) == {"gpu", "torch", "cuda", "numpy", "warp", "precision", "opencv"},
        "Incomplete runtime",
    )
    return dict(
        registered=when.isoformat(),
        began=min(stamps)[0].isoformat(),
        finished=max(e for _, e in stamps).isoformat(),
        registry_sha256=REGISTERED,
        runtime=environment,
        records=len(stamps),
        hashes={k: hashlib.sha256(tables[k].encode()).hexdigest() for k in FILES},
    )


def summary(tables, when, settings, tasks, manifest):
    all_events, z, geo, h, ok = decode(tables)
    metadata = provenance(tables, when, h, ok, manifest)
    values = all_events[..., : len(ARMS), :]
    longer = all_events[..., len(ARMS) :, :]
    estimates = describe(values[..., 0], values[..., 1], longer[..., 0], longer[..., 1])
    return dict(**estimates, perception=perception(settings, tasks, z, geo, h, ok), audit=metadata)


def check(traces=None, out=None):
    when = registry()
    settings, tasks = load()
    if out is not None:
        require(traces is not None and not out.exists(), "Supply traces and a new output directory")
    files = None if out is not None else archives()
    if traces is None:
        tables = {k: (ROOT / k).read_text() for k in FILES}
    else:
        tables = tabulate(traces, settings, tasks)
    result = summary(tables, when, settings, tasks, files)
    if out is None:
        require(result == read(ROOT / "summary.json"), "Different study results")
        for k, v in tables.items():
            require(v == (ROOT / k).read_text(), f"Published table differs for {k}")
    else:
        out.mkdir(parents=True)
        for name, text in tables.items():
            (out / name).write_text(text)
        (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, v in result["estimates"].items():
        print(name, v["solved"], "/", v["n"], v["rate_pct"], v["interval95_pct"])
    for name, v in result["comparisons"].items():
        print(name, v["gain_pp"], v["interval_pp"])
    for name, v in result["curves"].items():
        print(name, {k: t["solved"] for k, t in v["limits"].items()})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, help="Directory containing all 17,280 recorded batches")
    p.add_argument(
        "--out", type=Path, help="Write a new audit instead of comparing with the release"
    )
    args = p.parse_args()
    check(**vars(args))
