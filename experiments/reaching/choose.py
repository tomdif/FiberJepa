"""Select candidates before loading Reacher supervision. All fitted selectors are frozen."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from experiments.decision import study as push
from experiments.decision.signals import inputs
from experiments.decision.source import HOME, baseline, dataset, digest
from experiments.transfer.records import read, require, sha, write

from .inputs import (
    FIELDS,
    FILES,
    LEWM,
    PROGRESS,
    SOURCE,
    SOURCE_ID,
    SPLITS,
    load,
    load_code,
    measure,
)

DOC = Path("benchmarks/decision/reaching")
ROOT = Path("experiments/reaching")
RUN = Path("results/reaching")
LOCK = DOC / "registration.json"
CHOICES = DOC / "choices.json"
NAMES = ("lewm", "temporal", "base40", "reacher_relation", "base42", "push_relation")
LEARNED = ("terminal_direct", "terminal_region", "trajectory_direct", "trajectory_region")
KEYS = (*NAMES, *LEARNED)
ORDER = 46203927
DRAWS = 50000
BOOT = 9647331
PAIRS = (
    ("terminal_region", "base42"),
    ("terminal_region", "push_relation"),
    ("terminal_region", "reacher_relation"),
    ("terminal_region", "terminal_direct"),
    ("terminal_region", "lewm"),
    ("terminal_region", "temporal"),
    ("terminal_region", "base40"),
    ("reacher_relation", "base40"),
    ("trajectory_region", "terminal_region"),
    ("trajectory_region", "trajectory_direct"),
)


def design():
    files = [ROOT / (stem + ".py") for stem in ("inputs", "choose", "report")]
    files.extend([push.LOCK, push.HERE / "analysis.py", DOC / "protocol.md"])
    return dict(
        input_sha256={str(k): sha(k) for k in files},
        upstream=FILES,
        d_jepa_tree=SOURCE,
        lewm=LEWM,
        progress_jepa=PROGRESS,
        weights=read(push.LOCK)["weights"],
        seeds=list(push.BASIS),
        splits=SPLITS,
        order=list(KEYS),
        shuffle=ORDER,
        pairs=list(map(list, PAIRS)),
        bootstrap=BOOT,
        draws=DRAWS,
    )


def verify():
    require(read(LOCK)["design"] == design(), "Study changed")
    push.verify(None)


def select(logits, ids):
    """Return original candidate IDs. Any tied maxima are counted and disclosed."""
    require(logits.shape == ids.shape and torch.isfinite(logits).all(), "Scoring")
    keep = logits == logits.amax(1, keepdim=True)
    tied = int((keep.sum(1) > 1).sum())
    return ids.masked_fill(~keep, 64).amin(1), tied


def apply(root, folder, bank, panel):
    z = panel["features"]
    ranks = panel["ranks"]
    ids = bank["candidate_ids"]
    rows = torch.arange(len(ids))[:, None]
    external = ids[rows, panel["choices"]]
    fusion = 0.42 * ranks[..., 0] + 0.58 * ranks[..., 1]
    base, ties = select(-fusion, ids)
    x = dict(features=z.numpy(), base_scores=fusion.numpy(), candidate_ids=ids.numpy())
    selector = baseline(root, x)
    relational = ids[rows[:, 0], torch.as_tensor(selector)]
    fixed = torch.cat([external, base[:, None], relational[:, None]], 1)
    require(fixed.shape == (len(ids), len(NAMES)), "Fixed controls")
    fields = {**bank, "features": z}
    perm = torch.tensor(np.random.default_rng(ORDER).permutation(63))
    originals = {}
    shuffled = {}
    for v in ("terminal", "trajectory"):
        q = push.restrict(fields, v)
        originals[v] = inputs(q, v)
        shuffled[v] = inputs({k: x if k.endswith("_goal") else x[:, perm] for k, x in q.items()}, v)
    out = {}
    audit = {"base42_tied_maxima": ties, "gated": int(panel["gates"].sum()), "fits": {}}
    for seed in push.BASIS:
        table = []
        info = {}
        for tag in LEARNED:
            p = folder / f"fit_{seed}" / (tag + ".pt")
            net = push.restore(p, read(push.LOCK)["weights"][str(seed)][tag], seed, tag)
            view = tag.split("_")[0]
            choice, n = select(net(originals[view])[0], ids)
            alt, m = select(net(shuffled[view])[0], ids[:, perm])
            info[tag] = dict(tied_maxima=n, shuffle_tied=m, changed=int((choice != alt).sum()))
            table.append(choice)
        out[str(seed)] = torch.cat((fixed, torch.stack(table, 1)), 1).numpy().astype("<i8")
        audit["fits"][str(seed)] = info
    return out, audit


@torch.no_grad()
def choose(root, folder, models, bank):
    # Include no side information for the learned selectors. In particular,
    # source keys never enter a cost, embedding or neural network.
    fields = {k: torch.as_tensor(bank[k]).float() for k in FIELDS}
    fields["candidate_ids"] = torch.from_numpy(bank["candidate_ids"])
    groups = []
    for start in range(0, len(bank[SOURCE_ID]), 16):
        groups.append(measure(models, {k: v[start : start + 16] for k, v in fields.items()}))
    cols = {
        k: torch.cat(t)
        for k, t in zip(
            ("features", "choices", "ranks", "gates"), zip(*groups, strict=True), strict=True
        )
    }
    selected, audit = apply(root, folder, fields, cols)
    selected["sources"] = bank[SOURCE_ID]
    return selected, dict(
        selected={k: digest(v) for k, v in selected.items()},
        features=digest(cols["features"].numpy()),
        audit=audit,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("register", "verify", "predict", "replay"))
    cli.add_argument("--root", type=Path, default=HOME)
    cli.add_argument("--push", type=Path, default=push.RUN)
    cli.add_argument("--folder", type=Path, default=RUN)
    a = cli.parse_args()
    if a.mode == "register":
        require(
            not LOCK.exists() and not CHOICES.exists() and not a.folder.exists(), "Study underway"
        )
        write(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), design=design()))
    verify()
    print("Registration", sha(LOCK), flush=True)
    if a.mode in ("verify", "register"):
        return
    push.setup()
    push.verify(a.push, True)
    models = load_code(a.root)
    result = dict(registration=sha(LOCK), splits={})
    if a.mode == "predict":
        require(not CHOICES.exists(), "Choices already published")
    a.folder.mkdir(parents=True)
    with dataset(a.root) as data:
        used = set()
        for label, n in SPLITS.items():
            bank = load(data, label)
            require(not (used & set(bank[SOURCE_ID])), "Overlapping source keys")
            used.update(bank[SOURCE_ID])
            table, row = choose(a.root, a.push, models, bank)
            path = a.folder / (label + ".npz")
            with path.open("xb") as f:
                np.savez_compressed(f, **table)
            result["splits"][label] = row
            count = sum(
                v["changed"] for scores in row["audit"]["fits"].values() for v in scores.values()
            )
            print(label, n, "shuffled changes", count, flush=True)
    if a.mode == "predict":
        write(CHOICES, result)
    else:
        require(result == read(CHOICES), "Different choices")
    print("Receipt", sha(CHOICES))


if __name__ == "__main__":
    main()
