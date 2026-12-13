"""Paired development runner for multiple search variants at two image rates."""

from __future__ import annotations

import argparse
import csv
import io
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from fiber.uncertainty import build

from .exploration import trial
from .interval import collect
from .placement_report import HEAD, PANELS, prefix, rank, sources
from .transcript import DOCS, FITS, ROOT, check, emit, inventory, read, sha
from .transfer import PUSH, Endpoints, receipt, replay, setup
from .transfer_lock import lock
from .transfer_methods import weights
from .transfer_report import describe, hits, pair
from .turn_return import Arcs
from .uncertainty import MODES, config
from .uncertainty_report import LEDGER as PREVIOUS
from .uncertainty_report import decode as earlier
from .uncertainty_report import metadata


def agent(module, k, s, step):
    if hasattr(module, "make_agent"):
        return module.make_agent(k, s, step)
    actor = build(weights("unified", s), "cpu", step, "pose")
    return module.install(actor, k)


def expected(module, prior, k, s, step):
    if hasattr(module, "policy_spec"):
        return module.policy_spec(prior, k, s, step)
    who = metadata(prior, step, "pose", s, "cpu")
    if (spec := module.TRIALS[k]) is not None:
        who[module.KEY] = asdict(spec)
    return who


@torch.inference_mode()
def run(module, methods, seeds, steps, panels, raw, verify):
    from fiber.evaluate import save_result

    setup()
    base, _ = lock(True)
    for p in panels:
        db = Endpoints(PUSH, True) if p == "archived" else Arcs("practice")
        for step in steps:
            for s in seeds:
                for k in methods:
                    t = time.monotonic()
                    who = agent(module, k, s, step)
                    check(
                        who.step == step
                        and who.meta["forecasts"] == 641
                        and who.meta == expected(module, base, k, s, step),
                        "Policy mismatch",
                    )
                    cfg = config(step, k, p, s, db.digest, who.meta)
                    path = raw / p / str(step) / str(s) / (k + ".json")
                    proof = path.with_suffix(".verified.json")
                    if not path.exists():
                        check(not verify and not proof.exists(), "Missing commands")
                        rows = collect(who, db, 90)
                        check(not path.exists(), "Collision")
                        save_result(path, dict(config=cfg, records=rows))
                    doc = read(path)
                    check(doc["config"] == cfg, "Provenance")
                    replay(db, doc["records"], len(db.rows))
                    emit(
                        proof,
                        receipt(path, "development", doc["records"]),
                        not verify and not proof.exists(),
                    )
                    print(
                        k,
                        step,
                        s,
                        p,
                        "replayed",
                        len(db.rows),
                        round(time.monotonic() - t, 2),
                        flush=True,
                    )


def identity(module):
    check("ordinary" in module.TRIALS and module.TRIALS["ordinary"] is None, "No ordinary arm")
    name = module.EXPERIMENT
    # The shorter hindsight asset name belongs to the six fitted checkpoints.
    suffix = "hindsight-practice" if name == "hindsight" else name
    return ROOT / name, DOCS / name, "unified-" + suffix


def tasks(module):
    origin = sources()
    for step in MODES:
        for p in PANELS:
            cases, sig = origin[p]
            for k in module.TRIALS:
                for j, s in enumerate(FITS):
                    yield step, p, k, j, s, cases, sig


def extract(module, raw):
    root, _, name = identity(module)
    manifest = inventory(name)
    seen = set()
    prior, _ = lock()
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(("step", *HEAD))
    for step, p, k, j, s, cases, sig in tasks(module):
        path = raw / p / str(step) / str(s) / (k + ".json")
        proof = path.with_suffix(".verified.json")
        for q in (path, proof):
            f = str(root / q.relative_to(raw))
            check(f not in seen and sha(q.read_bytes()) == manifest[f]["sha256"], "Release")
            seen.add(f)
        doc = read(path)
        cfg = config(step, k, p, s, sig, expected(module, prior, k, s, step))
        check(doc["config"] == cfg, "Spec")
        check(read(proof) == receipt(path, "development", doc["records"]), "Replay")
        for r, c in zip(doc["records"], cases, strict=True):
            check(all(r[t] == c[t] for t in ("episode", "row", "start")), "Identity")
            writer.writerow((step, *prefix(p, k, s, c), trial(r, 2, 90)))
    check(seen == set(manifest), "Unexpected file")
    return text.getvalue()


def decode(module, text):
    reader = csv.reader(io.StringIO(text))
    check(tuple(next(reader)) == ("step", *HEAD), "Order")
    tables = {}
    n = 0
    for step, p, k, j, s, cases, sig in tasks(module):
        data = tables.setdefault((step, p), {})
        a = data.setdefault(k, np.zeros((len(cases), len(FITS)), int))
        for i, c in enumerate(cases):
            *keys, t = next(reader)
            check(keys == list(map(str, (step, *prefix(p, k, s, c)))), "Alignment")
            a[i, j] = int(t)
            n += 1
        check(a.min() >= 0 and a.max() <= 90, "Limit")
    check(next(reader, None) is None and n == 2304 * len(module.TRIALS), "Counts")
    return tables, n


def score(a):
    return int(sum(w * hits(a, t).sum() for t, w in ((25, 2), (50, 1), (90, 4)))), int(
        np.where(a == 0, 90, a).sum()
    )


def report(module, text):
    tables, n = decode(module, text)
    if hasattr(module, "baseline"):
        old = module.baseline()
    else:
        old = {key: group["pose"] for key, group in earlier(PREVIOUS.read_text()).items()}
    results = {}
    for k in module.TRIALS:
        panels = {}
        points = cost = 0
        for (step, p), group in tables.items():
            a = group[k]
            b = group["ordinary"]
            w = 2 if p == "archived" else 1
            x, y = score(a)
            points += w * x
            cost += w * y
            panels[f"{p}_{step}"] = dict(
                **describe(a, 90),
                versus={str(t): pair(a, b, t) for t in (25, 50, 75, 90)},
            )
        results[k] = dict(points=points, cost=cost, panels=panels)
    repeated = {
        f"{step}_{p}": int(np.sum(group["ordinary"] != old[step, p]))
        for (step, p), group in tables.items()
    }
    return dict(
        ledger=sha(text.encode()),
        total=n,
        repeated=repeated,
        selected=rank(results),
        methods=results,
    )


def main(module):
    root, folder, _ = identity(module)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run", "replay", "report"))
    cli.add_argument("--methods", choices=module.TRIALS, nargs="+", default=tuple(module.TRIALS))
    cli.add_argument("--seeds", type=int, choices=FITS, nargs="+", default=FITS)
    cli.add_argument("--panels", choices=PANELS, nargs="+", default=PANELS)
    cli.add_argument("--steps", type=int, choices=MODES, nargs="+", default=MODES)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--write", action="store_true")
    a = cli.parse_args()
    if a.mode != "report":
        check(not a.write, "Use --write with report")
        run(module, a.methods, a.seeds, a.steps, a.panels, a.raw or root, a.mode == "replay")
    else:
        check(a.raw or not a.write, "Need raw simulations")
        ledger = folder / "practice.csv"
        text = extract(module, a.raw) if a.raw else ledger.read_text()
        result = report(module, text)
        emit(ledger, text, a.write)
        emit(folder / "practice.json", result, a.write)
        for k, v in result["methods"].items():
            print(
                k,
                v["points"],
                v["cost"],
                [(x["by_command"][24], x["solved"]) for x in v["panels"].values()],
            )
        print(result["repeated"], result["selected"])
