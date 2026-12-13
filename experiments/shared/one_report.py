"""Reconcile the three refinement objectives on matched development inputs."""

from __future__ import annotations

import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import one_refresh
from .assignment import CHANNELS, CONDITIONS, grade, margins
from .challenge import digest
from .discovery import fixed, reference
from .one_replay import CORE, PANELS, VARIANTS, base, proof, rel, settings, tracker
from .transcript import DOCS, ROOT, TASKS, check, counts, emit, inventory, packet, read, sha
from .transfer_report import pair

HOME = DOCS / "one"
CONTROL = HOME / "development.csv"
ORIGINAL = HOME / "earlier.csv"
PREDICT = HOME / "switch.csv"
META = HOME / "training.json"
BANK = HOME / "rank.json"
REPORT = HOME / "summary.json"
BUNDLE = "shared-one"
STEMS = ("shared_full_0", "shared_plain_0")
MODELS = Path("models/shared")
KEYS = "fit panel setting index row episode start first".split()
TARGET = "fit task index alternative visible channel original modified assignment".split()


def path(stem):
    return MODELS / (stem + ".pt")


def inspect(files, variants=VARIANTS):
    import torch

    torch.set_num_threads(2)

    def load(stem):
        f = path(stem)
        check(digest(f) == files[str(f)]["sha256"], "Checkpoint")
        obj = torch.load(f, map_location="cpu", weights_only=True)
        check(all(torch.isfinite(v).all() for v in obj["model"].values()), "Weights")
        return obj

    shared = {k: load(k + "_0")["model"] for k in ("local", "roles")}
    meta = {}
    for v in variants:
        u = load(base(v))
        t = load(tracker(v))
        check(u["variant"] == v and u["seed"] == u["parent_seed"] == 0, "Training")
        check(
            u["steps"] == u["step"] + 1 == 16000
            and u["small"] is None
            and u["bs"] == 96
            and u["pairs"] == 16,
            "Examples",
        )
        check(u["parent_sha256"] == files[str(path("shared_full_0"))]["sha256"], "Initializer")
        check(u["interventions"]["pairs_per_task"] == 8192 and u["parameters"] == 4502090, "Model")
        check(
            [r["through"] for r in u["history"]] == [1, 10, 100, *range(500, 16001, 500)], "Steps"
        )
        for refs in (u["sources"], t["files"]):
            check(all(digest(k) == h for k, h in refs.items()), "Training provenance")
        check(t["parameters"] == 4649295 and t["steps"] == t["step"] + 1 == 74000, "Tracker")
        check(
            t["source"]
            == {
                path(k).name: files[str(path(k))]["sha256"] for k in (base(v), "roles_0", "local_0")
            },
            "Assembly",
        )
        for key, weights in (
            ("backbone", u["model"]),
            ("lens.local", shared["local"]),
            ("lens.roles", shared["roles"]),
        ):
            for k, val in weights.items():
                check(torch.equal(val, t["model"][key + "." + k]), "Assembly tensors")
        same = {k: x for k, x in u.items() if k not in {"model", "variant", "history"}}
        same["probes"] = [x["probe"] for x in u["history"]]
        check(meta.setdefault("matched", same) == same, "Unmatched training")
        meta[v] = dict(
            base=digest(path(base(v))), tracker=digest(path(tracker(v))), history=u["history"]
        )
    return meta


def assignment(files, root=ROOT, variants=VARIANTS):
    stream = io.StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(TARGET)
    baselines = {k: k for k in STEMS}
    fits = {**baselines, **{v: base(v) for v in variants}}
    for task in TASKS:
        old = None
        for label, name in fits.items():
            f = Path("assignment") / name / (task + ".npz")
            check(digest(root / f) == files[str(ROOT / f)]["sha256"], "Predictions")
            with np.load(root / f, allow_pickle=False) as data:
                x = dict(data)
            check(x["ckpt"].tobytes().hex() == files[str(path(name))]["sha256"], "Network")
            check(
                x["ids"].tolist() == [list(map(int, i)) for i in reference()[task]], "Switch cases"
            )
            a = x["controls"]
            total = a.sum(2, dtype=np.float64)
            check(
                a.shape == (64, 5, 25, 5)
                and np.abs(a).max() <= 1
                and np.abs(total - total[:, :1]).max() < 3e-5,
                "Sums",
            )
            check(
                np.array_equal(a[:, :, -5:], np.broadcast_to(a[:, :1, -5:], a[:, :, -5:].shape)),
                "Last block",
            )
            same = {k: x[k] for k in ("controls", "ids", "jitter", "difference", "rgb_sha")}
            if old is not None:
                check(
                    all(np.array_equal(old[k], item) for k, item in same.items()), "Different input"
                )
            old = same
            n = 3 if label in STEMS else 4
            check(
                x["costs"].shape == (64, n, 5, 5) and np.isfinite(x["costs"]).all(),
                "Distance matrices",
            )
            score = grade(margins(x["costs"]))
            for i in range(64):
                for j, alt in enumerate(CONDITIONS):
                    flag = int(x["difference"][i, j] >= 0.5)
                    for k, channel in enumerate(CHANNELS[:n]):
                        w.writerow([label, task, i, alt, flag, channel, *score[i, k, j]])
    return stream.getvalue()


def controls(files, root=ROOT, variants=VARIANTS, previous=False):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(KEYS)
    options = {}
    for v in variants:
        for p in PANELS:
            proofset = {}
            if previous:
                r = proof(v, p)
                check(digest(root / r) == files[str(ROOT / r)]["sha256"], "Replay digest")
                proofset = read(root / r)
            for k in settings(v, p):
                f = rel(v, p, k)
                if not previous:
                    f = one_refresh.HOME / f
                cfg, tab = packet(f, files, root)
                pol = cfg["policy"]
                check(
                    pol["ckpt"] == files[str(path(tracker(v)))]["sha256"] and pol["commit"] == 5,
                    "Actor",
                )
                check(pol["parameters"] == 4649295 and pol["updates"] == 74000, "Assembly")
                check(
                    cfg["variant"] == k
                    and not cfg["history"]
                    and cfg["task"] == (p if p in TASKS else "pusht"),
                    "Panel",
                )
                check(len(tab) == (64 if p in TASKS else 256), "Block count")
                if p == "practice":
                    check(
                        cfg["input_sha256"] == digest(DOCS / "arrangements/practice.jsonl"),
                        "Practice",
                    )
                rule = {q: pol[q] for q in ("forecasts", "rule")}
                if previous:
                    options[str(f)] = rule
                    d = proofset.pop(str(f))
                else:
                    check(cfg == one_refresh.config(v, p, k, pol), "Search code")
                    check(options.setdefault(k, rule) == rule, "Search changed")
                    proof_path = f.with_suffix(".verified.json")
                    check(
                        digest(root / proof_path) == files[str(ROOT / proof_path)]["sha256"],
                        "Proof file",
                    )
                    d = read(root / proof_path) | {"variant": v}
                data = read(root / f)
                actions = sha(
                    b"".join(bytes.fromhex(row["actions_sha256"]) for row in data["records"])
                )
                check(
                    d
                    == dict(
                        file=digest(root / f),
                        lock=pol["ckpt"],
                        records=len(tab),
                        commands=actions,
                        variant=v,
                    ),
                    "Replay",
                )
                for i, x in enumerate(tab):
                    w.writerow([v, p, k, i, *x])
            check(not proofset, "Extra replay")
    return buf.getvalue(), options


def analyze_controls(text, variants=VARIANTS):
    rows = csv.reader(io.StringIO(text))
    check(next(rows) == KEYS, "Columns")
    refs = {k: [tuple(map(int, x)) for x in a] for k, a in reference().items()}
    refs["practice"] = [(i * 26, i, 0) for i in range(256)]
    data = {}
    total = 0
    for v in variants:
        for p in PANELS:
            for k in settings(v, p):
                n = 64 if p in TASKS else 256
                group = [next(rows) for _ in range(n)]
                check(all(r[:4] == [v, p, k, str(i)] for i, r in enumerate(group)), "Ledger order")
                idx = [tuple(map(int, r[4:7])) for r in group]
                check(len({x[1] for x in idx}) == n and refs.setdefault(p, idx) == idx, "Pairing")
                data[v, p, k] = np.array([int(r[-1]) for r in group])
                total += n
    check(next(rows, None) is None, "Unexpected rows")
    if len(variants) == 3:
        check(total == 16896, "Attempt count")
    out = {}
    for k in CORE:
        selected = {}
        for p in (*PANELS, "validation"):
            block = {}
            for v in variants:
                block[v] = (
                    np.concatenate([data[v, t, k] for t in TASKS])
                    if p == "validation"
                    else data[v, p, k]
                )
            changes = {
                v: pair(a[:, None], block["paired"][:, None], 50)
                for v, a in block.items()
                if v != "paired"
            }
            selected[p] = dict(
                by_fit={v: counts(a) for v, a in block.items()}, relative_to_paired=changes
            )
        out[k] = selected
    return dict(
        trials=total, common=out, all_settings={"/".join(key): counts(a) for key, a in data.items()}
    )


def analyze_switch(text, variants=VARIANTS):
    rows = csv.reader(io.StringIO(text))
    check(next(rows) == TARGET, "Columns")
    table = defaultdict(list)
    seen = {}
    for task in TASKS:
        for v in (*STEMS, *variants):
            n = 3 if v in STEMS else 4
            for i in range(64):
                for a in CONDITIONS:
                    for channel in CHANNELS[:n]:
                        x = next(rows)
                        check(x[:4] == [v, task, str(i), a] and x[5] == channel, "Prediction order")
                        visible = int(x[4])
                        check(
                            visible in (0, 1) and seen.setdefault((task, i, a), visible) == visible,
                            "Threshold",
                        )
                        vals = list(map(float, x[-3:]))
                        check(all(q in (0, 0.5, 1) for q in vals), "Accuracy")
                        for p in (task, "all"):
                            for label in ("all", "visible") if visible else ("all",):
                                table[v, p, label, channel].append(vals)
    check(next(rows, None) is None and len(seen) == 1024, "Assignments")
    return {
        "/".join(k): dict(
            n=len(u), points=np.sum(u, axis=0).tolist(), rate=np.mean(u, axis=0).tolist()
        )
        for k, u in table.items()
    }


def run(raw, write):
    if raw is not None:
        files = inventory(BUNDLE) | inventory("shared-base") | inventory("shared-discovery")
        fits = inspect(files)
        route = fixed(raw, files, ("shared_full_0", *[tracker(v) for v in VARIANTS]))
        labels = assignment(files, raw)
        outcomes, options = controls(files, raw)
        historical, old_options = controls(files, raw, VARIANTS[:2], True)
        fits["search"] = options
        fits["earlier_search"] = old_options
        emit(META, fits, write)
        emit(BANK, route, write)
    else:
        check(not write, "Raw artifacts required")
        outcomes, labels = CONTROL.read_text(), PREDICT.read_text()
        historical = ORIGINAL.read_text()
    before = list(csv.reader(io.StringIO(historical)))[1:]
    current = list(csv.reader(io.StringIO(outcomes)))[1 : 1 + len(before)]
    check(
        len(before) == 12800
        and all(x[:-1] == y[:-1] for x, y in zip(before, current, strict=True)),
        "Revisited cases",
    )
    differences = [[*x, int(y[-1])] for x, y in zip(before, current, strict=True) if x[-1] != y[-1]]
    data = dict(
        outcomes=sha(outcomes.encode()),
        earlier=sha(historical.encode()),
        changed=differences,
        original=analyze_controls(historical, VARIANTS[:2]),
        labels=sha(labels.encode()),
        fits=digest(META),
        rank=digest(BANK),
        switch=analyze_switch(labels),
        control=analyze_controls(outcomes),
    )
    emit(ORIGINAL, historical, write)
    emit(CONTROL, outcomes, write)
    emit(PREDICT, labels, write)
    emit(REPORT, data, write)
    print(
        data["control"]["trials"],
        [(v, data["switch"][v + "/all/all/total"]["points"]) for v in VARIANTS],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--write", action="store_true")
    run(**vars(cli.parse_args()))
