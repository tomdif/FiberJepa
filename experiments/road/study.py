"""Freeze all algorithms and networks, then record label-free test selections."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from experiments.decision.source import digest
from experiments.decision.study import setup
from experiments.transfer.records import read, require, sha, write

from . import cache, fitting, reference
from .cache import DOC, HOME, RUN, SIZES, K
from .fitting import POLICIES, SEEDS

LOCK = DOC / "registration.json"
RECEIPT = DOC / "choices.json"
KEYS = (*reference.KEYS, *POLICIES)
SHUFFLE = 1529857
PAIRS = (
    *(("field", v) for v in KEYS if v != "field"),
    ("center", "native"),
    ("direct", "center"),
    ("point", "center"),
    ("field_alone", "native"),
    ("field_alone", "direct_alone"),
    *((v, "native") for v in reference.KEYS if v != "native"),
)


def fingerprint(data):
    """Digest nested state, including metadata and the type and shape of each tensor."""
    h = hashlib.sha256()

    def add(z):
        h.update(len(z).to_bytes(8, "big"))
        h.update(z)

    def visit(x):
        if isinstance(x, dict):
            add(b"dict")
            add(str(len(x)).encode())
            for k, v in sorted(x.items(), key=lambda item: str(item[0])):
                visit(k)
                visit(v)
        elif isinstance(x, torch.Tensor):
            add(b"tensor")
            a = x.detach().cpu().contiguous().numpy()
            require(np.isfinite(a).all(), "Invalid fit")
            add(str(a.shape).encode())
            add(a.dtype.str.encode())
            add(a.tobytes())
        else:
            add(json.dumps(x, sort_keys=True, allow_nan=False).encode())

    visit(data)
    return h.hexdigest()


def fits(folder):
    refs = reference.restore(folder / "reference")
    models = {k: fingerprint(v) for k, v in refs.items()}
    params = {}
    for seed in SEEDS:
        for mode in fitting.MODES:
            h = fitting.restore(folder / "fiber", seed, mode)
            models[f"{mode}_{seed}"] = fingerprint(h)
            net = fitting.model.Corrector(h["states"][12]["mu"].numel())
            net.load_state_dict(h["states"][12], strict=True)
            params[mode] = sum(v.numel() for v in net.parameters())
    return dict(
        models=models,
        parameters=params,
        scores={
            k: {j: v[j] for j in ("epoch", "alpha", "calibration_PDMS_0_to_1")}
            for k, v in refs["relation"]["models"].items()
        },
        switches={k: refs[k]["selection"] for k in reference.RELATIVE},
    )


def design():
    files = [
        Path("experiments/road") / f"{k}.py"
        for k in ("cache", "paths", "model", "reference", "fitting", "study", "report")
    ]
    files.extend([Path("experiments/decision") / f"{k}.py" for k in ("source", "study")])
    files.extend([Path("experiments/transfer/records.py"), DOC / "protocol.md", fitting.DEV])
    return dict(
        files={str(p): sha(p) for p in files},
        archive=cache.DATA,
        source=cache.SOURCE,
        draws=SIZES,
        methods=list(KEYS),
        seeds=list(SEEDS),
        shuffle=SHUFFLE,
        pairs=list(map(list, PAIRS)),
        epochs=list(fitting.EPOCHS),
        margin=fitting.MARGIN,
        center=fitting.CENTER,
        weight=fitting.WEIGHT,
    )


def check(folder=None):
    r = read(LOCK)
    require(r["design"] == design(), "Protocol changed")
    if folder:
        require(r["training"] == fits(folder), "Fit changed")
    return r


def selected(bank, root, folder):
    refs = reference.select(root, folder / "reference", bank)
    features = {k: bank.raw[k] for k in ("trajectory", "native_score")}
    gen = np.random.Generator(np.random.PCG64(SHUFFLE))
    perm = np.stack([gen.permutation(K) for _ in bank.tokens])
    i = np.arange(len(perm))
    altered = {k: v[i[:, None], perm] for k, v in features.items()}
    results = {}
    changed = {}
    for seed in SEEDS:
        states = {k: fitting.restore(folder / "fiber", seed, k) for k in fitting.MODES}
        ours = fitting.infer(features, states)
        shuffled = fitting.infer(altered, states)
        changed[str(seed)] = {k: int((v != perm[i, shuffled[k]]).sum()) for k, v in ours.items()}
        all_methods = {**refs, **ours}
        matrix = np.stack([all_methods[k] for k in KEYS], 1)
        require(
            matrix.dtype == np.int64
            and matrix.shape == (SIZES["test"], len(KEYS))
            and (matrix >= 0).all()
            and (matrix < K).all(),
            "Selections",
        )
        results[str(seed)] = matrix
    return results, changed


def record(bank, table):
    values = {
        str(seed): {k: digest(table[str(seed)][:, j]) for j, k in enumerate(KEYS)} for seed in SEEDS
    }
    return dict(
        order=fingerprint(list(bank.hashes)), scenes=fingerprint(list(bank.tokens)), choices=values
    )


def predict(root, folder, out, first):
    setup()
    check(folder)
    require(not out.exists(), "Existing choices")
    require(first != RECEIPT.exists(), "Prediction order")
    with cache.archive(root) as z:
        bank = cache.inputs(z, "test")
        table, change = selected(bank, root, folder)
    print("Shuffled decisions changed", sum(v for r in change.values() for v in r.values()))
    report = dict(registration=sha(LOCK), digest=record(bank, table), shuffled_changes=change)
    if not first:
        require(read(RECEIPT) == report, "Replay differs")
    with out.open("xb") as f:
        np.savez_compressed(f, **table)
    if first:
        write(RECEIPT, report)
    print("Choice receipt", sha(RECEIPT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "verify", "predict", "replay"))
    parser.add_argument("--folder", type=Path, default=RUN)
    parser.add_argument("--root", type=Path, default=HOME)
    opt = parser.parse_args()
    choices = opt.folder / "choices.npz"
    if opt.mode == "register":
        require(not any(f.exists() for f in (LOCK, RECEIPT, choices)), "Already started")
        write(
            LOCK,
            dict(
                utc=datetime.now(timezone.utc).isoformat(),
                design=design(),
                training=fits(opt.folder),
            ),
        )
    check(opt.folder if opt.mode != "verify" else None)
    print("Registration", sha(LOCK), flush=True)
    if opt.mode in ("predict", "replay"):
        predict(opt.root, opt.folder, choices, opt.mode == "predict")
