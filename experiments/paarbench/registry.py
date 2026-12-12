"""Bind the benchmark, policy, methods and target index before external evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path("benchmarks/paarbench")
LOCK = HERE / "frozen-lock.json"
METHOD = Path("experiments/paarbench")
INVENTORY = Path("benchmarks/artifacts/standard-models.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    files = [
        HERE / "frozen-protocol.md",
        HERE / "adapter-protocol.md",
        HERE / "segments.json",
        *[METHOD / name for name in ("__init__.py", "arena.py", "frozen.py", "registry.py")],
        *[METHOD / "fiber_response" / name for name in ("method.yaml", "adapter.py", "README.md")],
        *[
            Path("fiber") / f"{stem}.py"
            for stem in (
                "__init__",
                "anchor",
                "bridge",
                "occlusion",
                "push_panels",
                "border_search",
                "contact",
                "data",
                "evaluate",
                "examine",
                "missing",
                "pathflow",
                "population",
                "posterior",
                "push",
                "vision",
            )
        ],
        INVENTORY,
    ]
    models = json.loads(INVENTORY.read_text())["files"]
    needed = [
        "models/border.npz",
        "models/edge_prior.npz",
        *[f"models/{name}_{s}.pt" for s in (0, 42, 3072) for name in ("push", "path", "contact")],
    ]
    assets = json.loads((HERE / "segments.json").read_text())
    return dict(
        benchmark="0695d8e0649575ecc025a802a4ba0c9de0da4824",
        checkpoint_revision="2e1152cc8fa26217bf826f2799a7d542ed283226",
        data_revision="b0568eff6a55932c6ad03e6c8c86b4a5331a6b98",
        source={str(p): sha(p) for p in files},
        targets={k: r["sha256"] for k, r in assets.items()},
        weights={p: models[p]["sha256"] for p in needed},
    )


def check(local=False):
    seen = inputs()
    if seen != json.loads(LOCK.read_text()):
        raise ValueError("Frozen configuration changed")
    if local:
        for file, digest in seen["weights"].items():
            if sha(Path(file)) != digest:
                raise ValueError(file)
        for shape, digest in seen["targets"].items():
            if (
                sha(Path(f"research/PAARBench/data/pushobj_eval/val_{shape}/plan_targets.pkl"))
                != digest
            ):
                raise ValueError(shape)
    return seen


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--create", action="store_true")
    p.add_argument("--local", action="store_true")
    args = p.parse_args()
    if args.create:
        with LOCK.open("x") as f:
            f.write(json.dumps(inputs(), indent=2) + "\n")
    checked = check(args.local)
    print(
        "Checked",
        len(checked["source"]),
        "sources,",
        len(checked["weights"]),
        "weight references and",
        len(checked["targets"]),
        "target identities",
    )
