"""Record the final weights and traces in the declared comparison, without accessing test scores."""

from __future__ import annotations

import argparse
import hashlib
import json

from . import audit, evidence, protocol
from .download import digest
from .robot_data import ensure

SCALE = {
    "unified_micro42": ("micro", 1035048, 0.0004),
    "unified_s42": ("small", 4436016, 0.0004),
    "unified_base42": ("base", 17086608, 0.0003),
    "unified_large42": ("large", 56327584, 0.0002),
}
LARGE_SOURCE = "7fb4b46749156d8ef70c4179a0a36ffaa5df5b9768c250c4f4f3c8db80d27163"


def scale_identity(name):
    reference = audit.record(audit.ROOT / "train" / "unified_s42.json")
    other = audit.record(audit.ROOT / "train" / (name + ".json"))
    size, count, lr = SCALE[name]
    config, expected = other["training"], reference["training"]
    extra = {"size", "config", "lr", "sources"}
    ensure(
        {k: v for k, v in config.items() if k not in extra}
        == {k: v for k, v in expected.items() if k not in extra},
        "Unmatched scaling",
    )
    ensure(config["size"] == size and config["lr"] == lr and other["count"] == count, "Wrong size")
    ensure(
        config["config"]["motion"]
        and config["config"]["stereo"]
        and config["config"]["response"]
        and not config["config"]["aggregate"],
        "Wrong features",
    )
    code = dict(expected["sources"])
    if size == "large":
        code["fiber/multimodal/model.py"] = LARGE_SOURCE
    ensure(config["sources"] == code, "Unregistered implementation")
    for a, b in zip(reference["trace"], other["trace"], strict=True):
        ensure(
            all(a[k] == b[k] for k in ("source", "step", "secondary")), "Changed source schedule"
        )
    return other["checkpoint"]


LIMITS = {"limit8_s0": 8.0, "limitfree_s0": 1e30}


def limit_identity(name):
    """Hold source, data, initial seed, hardware and schedule fixed for the clipping study."""
    protocol.check_fit(protocol.PRIMARY)
    ref, run = (
        audit.record(audit.ROOT / "train" / (n + ".json")) for n in (protocol.PRIMARY, name)
    )
    ensure(run["count"] == ref["count"], "Changed size")
    ensure(
        run["training"] == {**ref["training"], "clip": LIMITS[name]},
        "Only the norm limit may change",
    )
    for i, j in zip(ref["trace"], run["trace"], strict=True):
        ensure(
            all(i[k] == j[k] for k in ("step", "source", "secondary", "lr")),
            "Clipping study changed order",
        )
    return run["checkpoint"]


TEMPORAL = ("temporal_s0", "temporal_s42", "temporal_s3072")
TEMPORAL_CODE = "77e8bc9f18220ed237bf631956e6097631ba3c6cd449fa24edeedd29b74b1ce8"


def temporal_identity(name):
    matched = name.replace("temporal_", "unified_")
    protocol.check_fit(matched)
    ref, run = (audit.record(audit.ROOT / "train" / (n + ".json")) for n in (matched, name))
    expected = ref["training"].copy()
    expected["config"] = dict(
        expected["config"], temporal=True, coordinates="fiber", refinement="none"
    )
    expected["sources"] = run["training"]["sources"]
    source = hashlib.sha256(json.dumps(expected["sources"], sort_keys=True).encode()).hexdigest()
    ensure(source == TEMPORAL_CODE and run["count"] == 4692756, "Unregistered temporal fit")
    ensure(run["training"] == expected, "Changed temporal recipe")
    for i, j in zip(run["trace"], ref["trace"], strict=True):
        ensure(
            all(i[k] == j[k] for k in ("step", "lr", "source", "secondary")),
            "Changed data schedule",
        )
    return run["checkpoint"]


PATHS = ("path_s0", "path_s42", "path_s3072")
PATHS_CODE = "bcc28f2c6aa1471b4841d395cf12f961fbbb0027b5ad5f1ea05ef16f7a4ac4cd"


def paths_identity(name):
    control = name == "path_end0"
    matched = protocol.PRIMARY if control else name.replace("path_", "unified_")
    protocol.check_fit(matched)
    ref, run = (audit.record(audit.ROOT / "train" / (n + ".json")) for n in (matched, name))
    expected = ref["training"].copy()
    expected["config"] = dict(
        expected["config"],
        temporal=False,
        coordinates="fiber",
        refinement="none",
        paths="endpoints" if control else "area",
    )
    expected["sources"] = run["training"]["sources"]
    source = hashlib.sha256(json.dumps(expected["sources"], sort_keys=True).encode()).hexdigest()
    ensure(source == PATHS_CODE and run["count"] == 4516164, "Unregistered path fit")
    ensure(run["training"] == expected, "Changed observation path recipe")
    for i, j in zip(run["trace"], ref["trace"], strict=True):
        ensure(
            all(i[k] == j[k] for k in ("step", "lr", "source", "secondary")),
            "Changed data schedule",
        )
    return run["checkpoint"]


SPHERE = ("sphere_s0", "sphere_s42", "sphere_s3072")
SPHERE_CODE = "514541fbf8b1966b287e86baa01f97c6d0154dfaa64811f0d8e86ef9b72c3263"


def sphere_identity(name):
    mixed = name == "sphere_mix0"
    matched = protocol.PRIMARY if mixed else name.replace("sphere_", "unified_")
    protocol.check_fit(matched)
    ref, run = (audit.record(audit.ROOT / "train" / (n + ".json")) for n in (matched, name))
    expected = ref["training"].copy()
    expected["config"] = dict(
        expected["config"], temporal=False, coordinates="fiber", refinement="none", paths="none"
    )
    expected.update(
        alignment="blend" if mixed else "sphere", match_diagnostic="top1" if mixed else "cosine"
    )
    expected["sources"] = run["training"]["sources"]
    source = hashlib.sha256(json.dumps(expected["sources"], sort_keys=True).encode()).hexdigest()
    ensure(source == SPHERE_CODE and run["count"] == 4436016, "Unregistered alignment fit")
    ensure(run["training"] == expected, "Changed alignment recipe")
    for i, j in zip(run["trace"], ref["trace"], strict=True):
        ensure(
            all(i[k] == j[k] for k in ("step", "lr", "source", "secondary")),
            "Changed data schedule",
        )
    return run["checkpoint"]


GROUPS = {
    "sphere": (*SPHERE, "sphere_mix0"),
    "paths": (*PATHS, "path_end0"),
    "size": protocol.SCALING,
    "shared": (protocol.PRIMARY, *protocol.REPEATS, protocol.MEAN),
    "ordered": protocol.ORDERED,
    "limits": tuple(LIMITS),
    "temporal": TEMPORAL,
    "scale": tuple(k for k in SCALE if k != "unified_s42"),
}
ROOT = audit.PAPER / "frozen"


def lock(name):
    if name in GROUPS["scale"]:
        sha = scale_identity(name)
    elif name in GROUPS["sphere"]:
        sha = sphere_identity(name)
    elif name in GROUPS["paths"]:
        sha = paths_identity(name)
    elif name in TEMPORAL:
        sha = temporal_identity(name)
    elif name in LIMITS:
        sha = limit_identity(name)
    else:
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
    if group == "scale":
        protocol.check_fit("unified_s42")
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
