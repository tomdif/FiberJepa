"""Freeze the DROID comparison, then score a panel using the registered settings.

Invoke from the project root using the H-JEPA evaluation environment. Uses
metadata and array digests for the split audit. The lock step does not decode
a curated image or load a held-out action sequence into a planner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from fiber import droid, motion
from fiber.evaluate import sha
from fiber.trajectory import gated, groups, metrics, straight
from scripts.cache_droid import CSV, episodes
from scripts.get_droid import FILES, SHA
from scripts.test_droid import HJ, MANIFEST, clip_set, predict, reference
from scripts.train_droid import files

SEEDS = (1, 1000, 10000)
PRIMARY = ("full", "aligned")
BASE = Path("results/droid/panel")
LOCK = BASE / "lock.json"
CODE = (
    "fiber/droid.py",
    "fiber/motion.py",
    "fiber/neural.py",
    "fiber/trajectory.py",
    "scripts/droid_panel.py",
    "scripts/test_droid.py",
    "scripts/cache_droid.py",
    "scripts/train_droid.py",
    "scripts/train_evidence.py",
    "scripts/reference_h.py",
    "scripts/get_droid.py",
)
UPSTREAM = (
    "traj_metrics.py",
    "droid_eval.py",
    "droid_data.py",
    "config/eval/droid_l2.yaml",
    "config/eval/droid_flat.yaml",
)
BATCH = 128


def require(ok, why):
    if not ok:
        raise ValueError(why)


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, data):
    with path.open("x") as f:
        f.write(json.dumps(data, allow_nan=False, indent=2) + "\n")


def split_registry():
    """Verify ordered partition membership, removed episodes and per-shard row counts."""
    require(sha(CSV) == FILES[CSV.name], "Unexpected DROID path list")
    assignment = episodes()
    planned = np.random.default_rng(932835).permutation(74896)
    require(np.array_equal([v[0] for v in assignment], planned), "Episode order")
    table = {}
    for split, a, b in (("dev", 0, 1536), ("confirm", 1536, 3072), ("train", 3072, 74896)):
        paths = files(split)
        data = [json.loads(p.read_text()) for p in paths]
        members = [e for d in data for e in d["episodes"]]
        require(np.array_equal(members, planned[a:b]), f"Unexpected membership on {split}")
        coverage = set()
        hashes = {}
        failures = Counter()
        for path, d in zip(paths, data):
            failures.update(d["issues"])
            npz = path.with_suffix(".npz")
            with np.load(npz, allow_pickle=False) as arrays:
                rows = arrays["rows"]
            require(rows.shape == (d["n"], 5), f"Invalid index for {path}")
            require(np.isin(rows[:, 0], d["episodes"]).all(), f"Unexpected episode in {path}")
            require(np.isin(rows[:, 1], [0, 1]).all(), "Unexpected camera")
            coverage.update(map(int, rows[:, 0]))
            hashes[path.stem] = sha(npz)
        table[split] = {
            "episodes": len(members),
            "episodes_with_any_window": len(coverage),
            "rows": sum(d["n"] for d in data),
            "shards": len(paths),
            "sha256": hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest(),
            "membership_sha256": hashlib.sha256(planned[a:b].astype("<i8").tobytes()).hexdigest(),
            "selection_issues": dict(failures),
            "index_and_actions": hashes,
        }
    return table


def register(path, variant, seed, train):
    name = str(path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    evidence = variant == "motion"
    steps = 5000 if evidence else 25000
    require(ck["seed"] == seed and ck["steps"] == steps and ck["step"] == steps - 1, name)
    if evidence:
        require(ck["manifest"] == train["sha256"], name)
        require(ck["bs"] == 128 and ck["lr"] == 0.002, name)
        net = motion.load(path)
        require(np.isclose(float(net.cuts[1]), 0.005), "Motion threshold")
    else:
        require(ck["variant"] == variant and ck["bs"] == 160 and ck["lr"] == 0.0016, name)
        for key in ("episodes", "shards", "sha256", "rows"):
            require(ck["info"][key] == train[key], f"{name} training {key}")
        net = droid.load(path)
    require(all(torch.isfinite(v).all() for v in net.state_dict().values()), name)
    return {
        "seed": seed,
        "variant": variant,
        "steps": steps,
        "path": name,
        "sha256": sha(path),
        "parameters": sum(p.numel() for p in net.parameters()),
    }


def registry():
    splits = split_registry()
    models = [
        register(Path(f"models/droid_{kind}_{seed}.pt"), kind, seed, splits["train"])
        for kind in PRIMARY
        for seed in SEEDS
    ]
    gate = register(Path("models/droid_motion.pt"), "motion", 400, splits["train"])
    return {
        "source": {p: sha(p) for p in CODE},
        "upstream": {p: sha(HJ / p) for p in UPSTREAM},
        "distribution": SHA,
        "curated_manifest": sha(MANIFEST),
        "training_csv": sha(CSV),
        "models": models,
        "motion": gate,
        "splits": splits,
        "settings": {
            "primary": "full",
            "correction": 0.0,
            "shrink": 1.0,
            "moves": 36,
            "motion_probability": 0.5,
            "probability_column": 1,
            "batch": BATCH,
            "dtype": "float32",
            "primary_statistic": "arithmetic mean of defined Frechet skills",
        },
    }


def freeze():
    BASE.mkdir(parents=True, exist_ok=True)
    require(not LOCK.exists(), "A registry already exists")
    require(not any((BASE / k).exists() for k in ("confirm", "curated")), "Results already present")
    data = registry()
    write(LOCK, {"utc": now(), **data})
    print(f"Locked {LOCK}  {sha(LOCK)}", flush=True)


def optional(value):
    return float(value) if np.isfinite(value) else None


@torch.inference_mode()
def evaluate(split, device):
    record = json.loads(LOCK.read_text())
    require("utc" in record, "Missing registration date")
    record.pop("utc")
    require(registry() == record, "The current code, models or data differ from the registry")
    output = BASE / split
    require(not output.exists(), "Use a new checkout to reproduce an existing evaluation")
    info = dict(
        start=now(),
        lock=sha(LOCK),
        split=split,
        torch=str(torch.__version__),
        numpy=np.__version__,
        device=str(device),
        arms={},
    )
    rgb, truth, ids = clip_set(split)
    n = len(ids)
    require(rgb.shape == (n, 2, 128, 128, 3) and rgb.dtype == np.uint8, "Input dimensions")
    require(truth.shape == (n, 36, 7) and np.isfinite(truth).all(), "Logged actions")
    require(
        len(np.unique(ids[:, [0, 2]], axis=0)) == n and (ids[:, 1] == 0).all(),
        "Camera or window ID",
    )
    if split == "curated":
        require(
            n == 16 and np.array_equal(ids[:, 0], np.arange(16)) and (ids[:, 2] == 4).all(), "Clips"
        )
    else:
        require(set(ids[:, 2]) == {0, 1}, "Incorrect sampling")
    info["inputs"] = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
    net = motion.load(record["motion"]["path"], device)
    probabilities = (
        torch.cat([net(x.to(device)) for x in torch.as_tensor(rgb).split(256)])
        .sigmoid()
        .cpu()
        .numpy()[:, 1]
    )
    payload = dict(ids=ids, truth=truth, probability=probabilities)
    for model in record["models"]:
        net = droid.load(model["path"], device)
        # Only the two endpoint frames enter predict(). No gripper, pose or past actions.
        raw = predict(net, rgb, device, BATCH, 0.0)
        name = model["variant"]
        plans = {name: raw}
        if name == "full":
            plans.update(straight=straight(raw), gated=gated(raw, probabilities))
        for arm, u in plans.items():
            label = f"{arm}_{model['seed']}"
            values = metrics(u, truth)
            scores = groups(values, ids)
            upstream = reference(u, truth, ids, split)
            if upstream:
                upstream = [{k: optional(v) for k, v in row.items()} for row in upstream]
            payload[label] = u
            info["arms"][label] = {"groups": scores, "official": upstream}
            print(label, {k: v["skill"] for k, v in scores.items()}, flush=True)
    with TemporaryDirectory(dir=BASE) as temp:
        temp = Path(temp)
        np.savez_compressed(temp / "paths.npz", **payload)
        info.update(finish=now(), sha256=sha(temp / "paths.npz"))
        write(temp / "outcomes.json", info)
        temp.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "lock", "dev", "confirm", "curated"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Re-enable the original evaluation's assertion checks")
    torch.set_num_threads(2)
    os.environ["HJEPA_HOME"] = str(Path("data/hjepa").resolve())
    sys.path.insert(0, str(HJ))
    if args.command == "audit":
        for k, v in split_registry().items():
            print(k, {name: x for name, x in v.items() if name != "index_and_actions"})
    elif args.command == "lock":
        freeze()
    else:
        evaluate(args.command, args.device)
