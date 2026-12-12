"""Train and run the preregistered navigation panel."""

import argparse
from pathlib import Path

import torch

from fiber.data import EVAL_SEEDS, SEEDS
from fiber.evaluate import evaluate, sha
from fiber.room import RoomPolicy, load, train


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--splits", nargs="+", default=["val", "official", "lewm", "test"])
    p.add_argument("--modes", nargs="+", default=["fiber", "linear", "inverse"])
    opt = p.parse_args()
    for seed in opt.seeds:
        path = Path(f"models/room_{seed}.pt")
        path.parent.mkdir(exist_ok=True)
        torch.set_num_threads(2)
        model = load(path) if path.exists() else train(seed=seed, out=path)
        torch.set_num_threads(1)
        for mode in opt.modes:
            if mode == "linear" and seed != opt.seeds[0]:
                continue
            policy = RoomPolicy(model, mode)
            policy.meta.update(
                seed=seed,
                ckpt=sha(path),
                trainable_parameters=sum(p.numel() for p in model.parameters()),
            )
            for split in opt.splits:
                for s in EVAL_SEEDS if split == "official" else [42]:
                    record = Path(f"results/tworoom/{mode}_s{seed}_{split}_e{s}.json")
                    print(record, flush=True)
                    evaluate(policy, "tworoom", split=split, seed=s, record=record)


if __name__ == "__main__":
    run()
