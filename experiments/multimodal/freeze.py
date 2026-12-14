"""Record the final weights and traces in the declared comparison, without accessing test scores."""

from __future__ import annotations

import argparse
import json

from . import audit, evidence, protocol
from .download import digest
from .robot_data import ensure

GROUPS = {
    "size": protocol.SCALING,
    "shared": (protocol.PRIMARY, *protocol.REPEATS, protocol.MEAN),
    "ordered": protocol.ORDERED,
}
ROOT = audit.PAPER / "frozen"


def lock(name):
    sha = protocol.check_fit(name)
    report = audit.trace(name)
    ensure(sha == report["sha256"], "Different checkpoint")
    log = audit.ROOT / "train" / (name + ".json")
    config = audit.record(log)["training"]
    return dict(
        name=name,
        model=sha,
        train=digest(log),
        parameters=report["parameters"],
        settings={
            k: v for k, v in config.items() if k not in ("training", "sources", "normalization")
        },
        source=config["sources"],
        training=config["training"],
        trace=dict(
            loss=report["loss"],
            clipped=report["clipped"],
            norm_median=report["norm_median"],
            norm_p99=report["norm_p99"],
            norm_max=report["norm_max"],
            probes=evidence.updates(name),
        ),
    )


def check_matched(group, records):
    fits = records["models"]
    if group == "size":
        evidence.same_training("joint_small", "joint_net")
        first = fits["joint_small"]["training"]
        ensure(all(d["training"] == first for d in fits.values()), "Scaling data")
    if group == "shared":
        evidence.same_training(protocol.PRIMARY, protocol.MEAN)
    if group == "ordered":
        for name in protocol.ORDERED:
            compare_representation(name)
    return records


def compare_representation(name):
    """Require identical sampling, configuration and hardware except the requested transform."""
    a, b = (audit.record(audit.ROOT / "train" / (k + ".json")) for k in (protocol.PRIMARY, name))
    x, y = a["training"], b["training"]
    ensure(
        {k for k in x.keys() | y.keys() if x.get(k) != y.get(k)}
        == {"variant", "config", "sources"},
        "Unmatched representation",
    )
    ensure({**x["config"], "coordinates": y["variant"]} == y["config"], "Different configuration")
    ensure(a["count"] == b["count"], "Representation size")
    for row, other in zip(a["trace"], b["trace"], strict=True):
        ensure(all(row[k] == other[k] for k in ("source", "secondary", "lr", "step")), "Data order")
    changed = {
        k
        for k in x["sources"].keys() | y["sources"].keys()
        if x["sources"].get(k) != y["sources"].get(k)
    }
    ensure(
        changed
        == {
            "experiments/multimodal/train.py",
            "fiber/multimodal/model.py",
            "fiber/multimodal/actions.py",
        },
        "Unexpected source changes",
    )


def run(group, write=False):
    audit.start()
    protocol.check()
    path = ROOT / (group + ".json")
    records = check_matched(
        group,
        dict(protocol=digest(protocol.PATH), models={name: lock(name) for name in GROUPS[group]}),
    )
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as f:
            f.write(json.dumps(records, indent=2, allow_nan=False) + "\n")
    ensure(audit.record(path) == records, "Different fit records")
    for name, d in records["models"].items():
        print(name, d["parameters"], d["model"])
    return records


def lookup(name):
    group = next(g for g, fits in GROUPS.items() if name in fits)
    data = audit.record(ROOT / (group + ".json"))
    ensure(data["protocol"] == digest(protocol.PATH), "Changed protocol after fitting")
    return data["models"][name]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=GROUPS)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    run(a.group, a.write)
