"""Assemble the practice choices into a single, independently loadable fit."""

from __future__ import annotations

import argparse
import tempfile
from functools import lru_cache
from pathlib import Path

import torch

from fiber import adaptation, duration
from fiber import unified_v2 as v2

from . import adapt_report, continuation_bench, loop_bench, rollout_bench, search_practice
from .challenge import digest
from .transcript import DOCS, FITS, check, emit, read

HOME = DOCS / "unified-v2"
MANIFEST = HOME / "fits.json"
MODELS = Path("models/unified-v2")


def path(seed):
    check(seed in FITS, "Fit")
    return MODELS / f"unified_v2_{seed}.pt"


def read_choice(name, report):
    root = DOCS / name
    ledger = root / "practice.csv"
    result = root / "practice.json"
    doc = read(result)
    check(doc == report(ledger.read_text()), "Practice evidence differs")
    return doc["selected"], {str(f): digest(f) for f in (ledger, result)}


@lru_cache
def selection():
    files = {}
    for module, k in ((rollout_bench, v2.CONTACT), (continuation_bench, v2.PROPOSAL + "_duration")):
        winner, proof = read_choice(
            module.EXPERIMENT, lambda text: search_practice.report(module, text)
        )
        check(k == winner, "Wrong practice choice")
        files.update(proof)
    estimate, proof = read_choice("adaptation", adapt_report.report)
    check(estimate in adaptation.TRIALS, "Unknown correction")
    files.update(proof)
    return estimate, files


def lineage(s):
    parent = loop_bench.path("hindsight", s)
    contact = rollout_bench.source(v2.CONTACT, s)
    proposal = continuation_bench.path(v2.PROPOSAL, s)
    files = {}
    for file, store in [
        (parent, loop_bench.metadata()),
        (contact, rollout_bench.metadata()),
        (proposal, continuation_bench.metadata()),
    ]:
        files[str(file)] = store[str(file)]["ckpt"]
    return files


def spec(s, estimator):
    check(estimator in adaptation.TRIALS, "Invalid estimator")
    return dict(
        version=2,
        seed=s,
        contact=v2.CONTACT,
        proposal=v2.PROPOSAL,
        duration=dict(duration.CONDITION),
        estimator=estimator,
        parents=lineage(s),
    )


def compose(s, estimator):
    info = spec(s, estimator)
    for file, h in info["parents"].items():
        check(digest(file) == h, "Unrecognized parent")
    base, contact, proposal = (
        torch.load(f, map_location="cpu", weights_only=True) for f in info["parents"]
    )
    rollout_bench.check_fit(v2.CONTACT, s, base, contact)
    continuation_bench.check_fit(v2.PROPOSAL, s, base, proposal)
    # The two fits differ from the same parent on disjoint sets of learned tensors.
    packet = dict(
        contact, prior_spec=proposal["prior_spec"], path_prior=proposal["path_prior"], v2_spec=info
    )
    check(v2.validate(packet) == info, "Unusable joint fit")
    return packet


def verify(path, expected):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    v2.validate(packet)
    check(loop_bench.identical(expected, packet), "Nonidentical training tensors or metadata")
    for step in (5, 10):
        model = v2.controller(path, interval=step)
        check(
            model.step == step
            and model.meta["v2_spec"] == packet["v2_spec"]
            and model.meta["ckpt"] == digest(path)
            and model.meta["parameters"] == v2.PARAMETERS,
            "Cadence or weights",
        )
    return digest(path)


def code():
    paths = [
        Path("fiber") / (name + ".py")
        for name in (
            "registration",
            "unified_v2",
            "combined",
            "combined_graph",
            "response",
            "adaptation",
            "rollout",
            "duration",
            "swept",
            "placement",
            "uncertainty",
            "interval",
            "retry",
            "spans",
            "contour/board",
        )
    ]
    paths.extend(
        Path("experiments/shared") / (name + ".py")
        for name in (
            "v2_fit",
            "rollout_bench",
            "continuation_bench",
            "adapt_report",
            "search_practice",
        )
    )
    return {str(p): digest(p) for p in paths}


def audit():
    doc = read(MANIFEST)
    estimator, proof = selection()
    check(doc["practice"] == proof and doc["code"] == code(), "Evidence changed")
    check(set(doc["weights"]) == {str(path(s)) for s in FITS}, "Set of fits")
    for s in FITS:
        record = doc["weights"][str(path(s))]
        check(
            record["spec"] == spec(s, estimator) and len(bytes.fromhex(record["ckpt"])) == 32,
            "Recipe",
        )
    return doc


def assemble(write):
    estimator, proof = selection()
    weights = {}
    HOME.mkdir(exist_ok=True, parents=True)
    MODELS.mkdir(exist_ok=True, parents=True)
    for s in FITS:
        packet = compose(s, estimator)
        out = path(s)
        if write and not out.exists():
            with out.open("xb") as f:
                torch.save(packet, f)
        weights[str(out)] = dict(spec=packet["v2_spec"], ckpt=verify(out, packet))
    check(len({v["ckpt"] for v in weights.values()}) == len(FITS), "Repeated fit")
    emit(MANIFEST, dict(weights=weights, practice=proof, code=code()), write)
    return audit()


def smoke():
    import numpy as np

    from .combined_stream import frames

    x, y = frames()
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "test.pt"
        for s in FITS:
            packet = compose(s, "both")
            torch.save(packet, out)
            verify(out, packet)
            for step in (5, 10):
                session = v2.Session(v2.controller(out, interval=step), y, 2)
                a = np.stack([session.advance(np.roll(x, i, axis=0)) for i in range(3)])
                check(a.shape == (3, step, 2), "Command shape")
                print("practice", s, step, a.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "assemble", "weights", "verify"))
    mode = parser.parse_args().mode
    torch.set_num_threads(2)
    if mode == "smoke":
        smoke()
    else:
        doc = audit() if mode == "verify" else assemble(mode == "assemble")
        for f, r in doc["weights"].items():
            print(f, r["spec"]["estimator"], r["ckpt"])
