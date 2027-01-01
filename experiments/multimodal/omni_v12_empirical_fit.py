"""Matched future paths under empirical, deliberately excited and mixed actions."""

from pathlib import Path

import torch

from . import omni_v12_empirical_data as data
from . import omni_v12_paired_fit as trainer
from .omni_v12_cache import file_digest, save_json

OUT = data.OUT.parent / "empirical_fit"
MODES = ["excited", "empirical", "mixed"]
SEED = 42
read = data.read


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.34)
    ref = read(trainer.OUT / "42/plan.json")
    assert ref["code"] == file_digest(Path(trainer.__file__)) and ref["parent"] == file_digest(
        trainer.parent.OUT / "plan.json"
    )
    base = read(trainer.parent.OUT / "plan.json")
    assert base["code"] == file_digest(Path(trainer.parent.__file__)) and base["policy"] == file_digest(
        Path(trainer.policy.__file__)
    )
    teacher, start = trainer.initial(SEED, base)
    assert start["sha"] == ref["start"] and trainer.SEEDS[SEED] == ref["tune"] == 9181
    inputs, sizes, files = trainer.parent.replay()
    assert sizes == ref["groups"] and files == base["inputs"]
    bank, counts = data.scan("cuda")
    spec = dict(
        code=file_digest(Path(__file__)),
        loader=file_digest(Path(data.__file__)),
        matched=file_digest(data.PLAN),
        fit=file_digest(trainer.OUT / "42/plan.json"),
        modes=MODES,
        start=ref["start"],
        seed=SEED,
        tune=ref["tune"],
        steps=trainer.STEPS,
        sets=counts,
        sources=trainer.parent.SOURCES,
        criterion="Same nine-source Chord pretraining, core windows, contexts, augmentations, loss and optimizer. Excited has four synthetic future paths. Empirical uses four independent paths drawn from existing training logs. Mixed uses the first two empirical and one antipodal synthetic pair per start. Refit all three from identical initialization on the exact training intersection. Always inspect 25 recorded panels and all 128 native control cases at commands 25 and 50. Compare with unmodified Chord and with equal-step offline Replay. The three fit folders all contain the Absolute objective. Single training seed pilot only. Do not promote on any capability loss.",
    )
    OUT.mkdir(exist_ok=True, parents=True)
    plan = OUT / "plan.json"
    if plan.exists():
        assert read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    print("sealed", lock, counts, flush=True)
    rng = read(trainer.OUT / "42/replay_2000.json")["states"]
    for mode in MODES:
        sub = OUT / mode
        sub.mkdir(exist_ok=True, parents=True)
        ck = sub / "absolute_2000.json"
        if not ck.exists():
            print("training", mode, flush=True)
            active = data.select(bank, mode)
            trainer.fit(inputs, sizes, active, counts, teacher, "absolute", lock, ref["tune"], sub)
            del active
        d = read(ck)
        assert d["plan"] == lock and d["sha"] == file_digest(ck.with_suffix(".pt")) and d["states"] == rng
        print("verified", mode, d["sha"], flush=True)


if __name__ == "__main__":
    run()
