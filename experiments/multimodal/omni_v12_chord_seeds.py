"""Repeat the original nine-source Chord training from independent initializations."""

from pathlib import Path

import torch

from . import omni_v12_chord_fit as train
from .omni_v12_cache import file_digest, save_json

OUT = train.OUT.parent / "chord_seeds"
SEEDS = [3072, 3073]


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.31)
    data, sizes, index = train.load()
    parent = train.OUT / "plan.json"
    b = train.read(parent)
    assert b["inputs"] == index and b["groups"] == sizes and b["seed"] == 42
    assert (
        b["steps"] == train.STEPS == 3000
        and b["batch"] == train.BATCH == 72
        and b["sources"] == train.SOURCES
    )
    for k, module in {
        "code": train,
        "coverage": train.coverage,
        "policy": train.policy,
        "prior": train.policy.prior,
        "visual": train.policy.visual,
        "encoder": train.policy.core,
        "covariance": train.covariance,
        "reference": train.reference,
    }.items():
        assert file_digest(Path(module.__file__)) == b[k]
    for seed in SEEDS:
        folder = OUT / str(seed)
        folder.mkdir(exist_ok=True, parents=True)
        spec = dict(
            b,
            parent_run=file_digest(parent),
            launcher=file_digest(Path(__file__)),
            seed=seed,
            modes=["chord"],
            criterion="Repeat the identical Chord training loop from scratch on the same nine-source data. Final step only. Independent seeds 3072 and 3073 in addition to 42. No single-domain changes. Compare before and after the same absolute branch updates, with an equal-update replay control, on the remaining reserved image-reaching set. Secondary goal identification and native retention. Check each seed separately. Retain original weights and omit any system with a capability loss from promotion.",
        )
        path = folder / "plan.json"
        if path.exists():
            assert train.read(path) == spec
        else:
            save_json(path, spec)
        lock = file_digest(path)
        print("sealed", seed, lock, flush=True)
        file = folder / "chord_3000.json"
        if file.exists():
            assert train.read(file)["plan"] == lock and train.read(file)["sha"] == file_digest(
                file.with_suffix(".pt")
            )
            continue
        previous, where = train.SEED, train.OUT
        try:
            train.SEED = seed
            train.OUT = folder
            train.fit(data, sizes, "chord", lock)
        finally:
            train.SEED, train.OUT = previous, where


if __name__ == "__main__":
    run()
