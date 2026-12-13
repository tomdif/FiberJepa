"""Run both published D-JEPA development recipes without opening the test outcomes."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.decision.study import setup
from experiments.transfer.records import require

from .cache import HOME, RUN, K, archive, training_cache, upstream

SEED = 20260910
SECOND = 20260911
RELATION = ("fusion", "mlp", "relation")
RELATIVE = ("boundary_only", "risk_relative")
KEYS = ("native", *RELATION, *RELATIVE)
EPOCHS = (8, 16, 32)


def to_tensors(bundle):
    # Save a weights-only-compatible local copy for inference.
    if isinstance(bundle, np.ndarray):
        return torch.from_numpy(bundle)
    if isinstance(bundle, np.generic):
        return bundle.item()
    if isinstance(bundle, dict):
        return {k: to_tensors(v) for k, v in bundle.items()}
    return bundle


def relative(learn, risk, base, variant):
    fit, a = risk.load_examples(base / "fit", "fit")
    calibration, b = risk.load_examples(base / "calibration", "calibration")
    learn.assert_identity(a, b)
    samples = fit + calibration
    groups = [risk.log_group(e["row"]["log_name"]) for e in samples]
    oof = {
        n: (
            np.full((len(samples), K), np.nan, np.float32),
            np.full((len(samples), K, 2), np.nan, np.float32),
        )
        for n in EPOCHS
    }
    for fold, (tr, va) in enumerate(risk.log_folds(groups)):
        require({groups[i] for i in tr}.isdisjoint(groups[i] for i in va), "Leakage")
        _, pred, _ = risk.fit(
            [samples[i] for i in tr],
            SECOND + fold * 100,
            variant,
            max(EPOCHS),
            EPOCHS,
            [samples[i] for i in va],
        )
        for n in EPOCHS:
            for k, slot in enumerate(oof[n]):
                require(np.isnan(slot[va]).all(), "Repeated prediction")
                slot[va] = pred[n][k]
    require(all(np.isfinite(item).all() for row in oof.values() for item in row), "Missing fold")
    chosen, _ = risk.calibrate(samples, oof, variant)
    epoch = chosen["epoch"]
    final, _, _ = risk.fit(samples, SECOND, variant, epoch, [epoch])
    return {"model": final[epoch], "selection": chosen}


def fit(root, folder):
    setup()
    learn, risk, _ = upstream(root)
    folder.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)
        with archive(root) as z:
            training_cache(z, base)
        out = base / "train"
        out.mkdir()
        learn.train(
            SimpleNamespace(
                fit_cache=base / "fit",
                calibration_cache=base / "calibration",
                output=out,
                device="cpu",
                seed=SEED,
                epochs=30,
                batch_size=16,
                lr=0.001,
            )
        )
        # This parameter file is created by the pinned trainer above inside
        # this new private temporary directory. No download is deserialized.
        orig = torch.load(out / "alignment.pt", map_location="cpu", weights_only=False)
        require(orig["test_used"] is False and tuple(orig["models"]) == RELATION, "Unexpected fit")
        torch.save(to_tensors({"models": orig["models"]}), folder / "relation.pt")
        for variant, info in orig["models"].items():
            print(
                variant, info["epoch"], info["alpha"], info["calibration_PDMS_0_to_1"], flush=True
            )
        for variant in RELATIVE:
            state = relative(learn, risk, base, variant)
            torch.save(to_tensors(state), folder / (variant + ".pt"))
            best = state["selection"]
            print(
                variant,
                {k: best[k] for k in ("epoch", "alpha", "risk_weight", "margin")},
                best["OOF_metrics"]["PDMS"],
                flush=True,
            )


def restore(folder):
    return {
        name: torch.load(folder / (name + ".pt"), map_location="cpu", weights_only=True)
        for name in ("relation", *RELATIVE)
    }


def select(root, folder, bank):
    setup()
    _, _, score = upstream(root)
    states = restore(folder)
    table = {k: [] for k in KEYS}
    for j in range(len(bank.tokens)):
        one = bank.one(j)
        anchor = int(one["native_score"].argmax())
        table["native"].append(anchor)
        for kind in KEYS[1:]:
            key = "relation" if kind in RELATION else kind
            row = score.predict(states[key], one, kind)
            require(
                row["native_candidate_id"] == anchor and not row["labels_used"], "Original scoring"
            )
            table[kind].append(row["candidate_id"])
    return {k: np.asarray(v, np.int64) for k, v in table.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HOME)
    parser.add_argument("--out", type=Path, default=RUN / "reference")
    args = parser.parse_args()
    fit(args.root, args.out)
