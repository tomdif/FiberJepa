"""Check and grade the registered Cube intervention at all five deadlines.

A row is a source episode with three dependent fits. A zero hit in the
archives is an unsuccessful episode, represented by an empty cell in the CSV.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from . import development
from .policies import weights
from .sources import DOC, check, digest, require

LOCK = DOC / "lock.json"
PIN = "c7bea12dcbfc972ae50b2b0830a778595ce62bb2dd642854685033047ac5c7c4"
MANIFEST = Path("benchmarks/artifacts/stride.json")
TESTS = [
    ("original", 15, 20),
    ("hjepa_l4", 15, 0),
    ("fixed", 10, 0),
    ("inverse", 10, 0),
    ("original", 30, -5),
]


def load(path):
    return json.loads(path.read_bytes())


def verify():
    require(digest(LOCK) == PIN, "Unexpected registration")
    lock = load(LOCK)
    for key, value in lock["source"].items():
        require(digest(key) == value, "Changed input " + key)
    require(lock["contrasts"] == [[k, t] for k, t, _ in TESTS], "Tests")
    panels = load(DOC / "panels.json")
    check(panels)
    return lock, panels


def previous(rows):
    with (DOC.parent / "reference-first.csv").open() as f:
        old = [r for r in csv.DictReader(f) if r["task"] == "cube"]
    for i, (a, b) in enumerate(zip(rows, old, strict=True)):
        require(
            i == int(b["case"])
            and a["episode"] == int(b["source_episode"])
            and a["start"] == int(b["start"])
            and b["hjepa_model"] == "hjepa_l4"
            and b["lewm_model"] == "lewm"
            and b["fiber_model"] == "fiber"
            and int(b["budget"]) == 30,
            "Different public case",
        )
    return old


def fields(lock):
    for family in ("methods", "references"):
        seeds = lock["fits" if family == "methods" else "reference_seeds"]
        for k in lock[family]:
            for seed in seeds:
                yield k, seed, f"{k}_{seed}"


def reference(path, lock, release, name, seed, n):
    v = load(path)
    key = f"references/cube/{name}/seed{seed}.json"
    require(v["release"] == release[key]["release"], "Planner or weights changed")
    cfg = "flat" if name == "lewm" else "l4"
    require(
        v["n"] == n == len(v["rows"])
        and v["split"] == "reserve"
        and v["config"] == lock["external"][f"h_jepa/config/eval/cube_{cfg}.yaml"]
        and v["identities"] == digest(DOC / "panels.json")
        and v["generator"] == lock["source"]["experiments/stride/reference.py"],
        "Solver input",
    )
    for i, row in enumerate(v["rows"]):
        require(row["row"] == i and row["solve"] and len(row["digest"]) == 64, "Missing solves")
    return [item["first"] for item in v["rows"]]


def collect(root, lock, panels, old):
    """Verify the archive and rebuild one row per source from the raw data."""
    require(development.run(root) == load(DOC / "development.json"), "Development traces")
    release = load(DOC.parent / "reference-runs.json")
    manifest = load(MANIFEST)["files"]
    files = {}
    for key, spec in manifest.items():
        p = Path(key).relative_to("results/stride")
        require(digest(root / p) == spec["sha256"], "Wrong file " + key)
        files[str(p)] = spec["sha256"]
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["panel", "case", "episode", "start", "pair", *(c for _, _, c in fields(lock))])
    for split in ("reserve", "public"):
        rows = panels[split]
        columns = []
        for name, seed, cell in fields(lock):
            if name in lock["methods"]:
                file = split + "/" + cell + ".npz"
                require(file in files, "Missing Fiber file")
                first, actions, metadata = development.read(root / file, rows)
                require(
                    metadata
                    == dict(
                        lock=PIN,
                        model=lock["weights"][weights(name, seed)],
                        split=split,
                        rule=name,
                        seed=seed,
                        rows=rows,
                        n=len(rows),
                    ),
                    "Wrong model or episode assignment",
                )
                if name == "fixed":
                    # Actions after a hit are zero. Compare every active prefix.
                    cap = np.where(first == 0, 30, first)
                    common = actions[cap.argmax()]
                    active = np.arange(30) < cap[:, None]
                    require(
                        np.array_equal(
                            actions[active], np.broadcast_to(common, actions.shape)[active]
                        ),
                        "Fixed actions vary",
                    )
            elif split == "reserve":
                file = split + "/" + cell + ".json"
                require(file in files, "Missing reference")
                first = reference(root / file, lock, release, name, seed, len(rows))
            else:
                prefix = "hjepa" if name == "hjepa_l4" else name
                first = [int(r[f"{prefix}_{seed}"] or 0) for r in old]
            columns.append(first)
        for i, a in enumerate(rows):
            w.writerow(
                [split, i, a["episode"], a["start"], a["pair"], *(v[i] or "" for v in columns)]
            )
    return out.getvalue()


def matrices(raw, lock, panels, old):
    reader = csv.DictReader(io.StringIO(raw))
    expected = ["panel", "case", "episode", "start", "pair", *(c for _, _, c in fields(lock))]
    require(reader.fieldnames == expected, "Expected the registered cells only")
    runs = list(reader)
    require(len(runs) == 150, "Incomplete tasks")
    data = {}
    for split in ("reserve", "public"):
        tasks = [r for r in runs if r["panel"] == split]
        for i, (r, p) in enumerate(zip(tasks, panels[split], strict=True)):
            require(
                None not in r
                and str(i) == r["case"]
                and all(str(p[k]) == r[k] for k in ("episode", "start", "pair")),
                "Task identity",
            )
        group = {}
        for name, seed, cell in fields(lock):
            values = [r[cell] for r in tasks]
            if name in lock["references"] and split == "public":
                prefix = "hjepa" if name == "hjepa_l4" else name
                require(values == [r[f"{prefix}_{seed}"] for r in old], "Public reference changed")
            require(
                all(v == "" or (v and v.isdigit() and 1 <= int(v) <= 30) for v in values), "Hit"
            )
            group.setdefault(name, []).append([int(v or 0) for v in values])
        data[split] = {k: np.array(v).T for k, v in group.items()}
    orig = np.array([[int(r[f"fiber_{s}"] or 0) for s in lock["fits"]] for r in old])
    diff = data["public"]["original"]
    changed = [
        dict(case=int(i), fit=lock["fits"][j], previous=int(orig[i, j]), now=int(diff[i, j]))
        for i, j in zip(*np.nonzero(orig != diff), strict=True)
    ]
    return data, changed


def hit(y, t):
    return (y > 0) & (y <= t)


def upper_loss(k, n):
    """One-sided 99% Clopper-Pearson upper bound on an episode-level rate."""
    require(0 <= k <= n and n > 0, "Invalid episode count")
    return 1.0 if k == n else float(beta.ppf(0.99, k + 1, n - k))


def registered(reserve, lock):
    target = reserve[lock["primary"]]
    n = len(target)
    require(
        target.shape == (100, 3) and all(y.shape == target.shape for y in reserve.values()),
        "Fit count",
    )
    idx = np.random.Generator(np.random.PCG64(lock["bootstrap"])).integers(
        n, size=(lock["draws"], n)
    )
    contrasts = []
    for name, t, margin in TESTS:
        a = hit(target, t)
        b = hit(reserve[name], t)
        # Integer differences preserve exact ties at a decision boundary.
        d = a.sum(1) - b.sum(1)
        totals = d[idx].sum(axis=1)
        factor = 100 / a.size
        lo, hi = np.quantile(totals, [0.005, 0.995])
        contrasts.append(
            dict(
                control=name,
                deadline=t,
                margin_pp=margin,
                target_success=int(a.sum()),
                control_success=int(b.sum()),
                delta_pp=round(float(d.sum() * factor), 8),
                interval99_pp=[round(float(z * factor), 8) for z in (lo, hi)],
                higher=int((d > 0).sum()),
                equal=int((d == 0).sum()),
                lower=int((d < 0).sum()),
                passes=bool(100 * lo > margin * a.size),
            )
        )
    any_loss = np.any((reserve["original"] != 0) & (target == 0), axis=1)
    k = int(any_loss.sum())
    upper = upper_loss(k, n)
    passed = [row["passes"] for row in contrasts]
    preserved = passed[-1] and upper < 0.05
    return dict(
        fits=lock["fits"],
        reference_seeds=lock["reference_seeds"],
        draws=lock["draws"],
        pcg64=lock["bootstrap"],
        paired_unit="source episode",
        tests=contrasts,
        episodes_losing_any_fit=k,
        episodes=n,
        upper99_loss_pct=round(100 * upper, 8),
        preservation=preserved,
        faster_with_preservation=passed[0] and passed[1] and preserved,
        beats_fixed_by_10=passed[2],
        beats_inverse_by_10=passed[3],
    )


def describe(track, lock):
    out = {}
    for name, z in track.items():
        fits = lock["fits"] if name in lock["methods"] else lock["reference_seeds"]
        out[name] = dict(
            attempts=int(z.size),
            **development.stats(z),
            counts_at_1_to_30=[int(hit(z, t).sum()) for t in range(1, 31)],
            all_fits_at_10=int(hit(z, 10).all(axis=1).sum()),
            all_fits_at_15=int(hit(z, 15).all(axis=1).sum()),
            all_fits_at_30=int(hit(z, 30).all(axis=1).sum()),
            per_fit={
                str(seed): development.stats(col) for seed, col in zip(fits, z.T, strict=True)
            },
        )
    return out


def main(root=None, out=None):
    lock, panels = verify()
    old = previous(panels["public"])
    if root:
        raw = collect(root, lock, panels, old)
    else:
        require(out is None, "Use original data to rebuild")
        raw = (DOC / "first.csv").read_text()
    groups, changed = matrices(raw, lock, panels, old)
    summary = dict(
        lock=PIN,
        panel_sizes={k: len(panels[k]) for k in groups},
        original_public_changes=changed,
        decision=registered(groups["reserve"], lock),
        panels={k: describe(group, lock) for k, group in groups.items()},
    )
    text = json.dumps(summary, allow_nan=False, indent=2) + "\n"
    for key, value in (("first.csv", raw), ("summary.json", text)):
        if out is None:
            require((DOC / key).read_text() == value, "Mismatch " + key)
        else:
            out.mkdir(exist_ok=True, parents=True)
            with (out / key).open("x") as fp:
                fp.write(value)
    print("Changes on original public cases", len(changed))
    for row in summary["decision"]["tests"]:
        print(row["control"], row["deadline"], row["delta_pp"], row["interval99_pp"], row["passes"])
    print("Speed with retained success", summary["decision"]["faster_with_preservation"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    main(**vars(p.parse_args()))
