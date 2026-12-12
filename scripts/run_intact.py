"""Paired, local comparison against the released three-seed Direct baseline."""

import argparse
from pathlib import Path

import torch

from fiber.data import EVAL_SEEDS, SEEDS, TASKS, Archive
from fiber.evaluate import Observations, evaluate
from fiber.intact import Intact, verify


@torch.inference_mode()
def run():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--splits", nargs="+", default=["official", "lewm"])
    p.add_argument("--batch", type=int)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(3)
    for seed in args.seeds:
        prior = Intact(args.task, seed, args.device)
        with Archive(args.task) as db:
            rows = db.episodes.sample("val", n=5)
            obs = Observations(db.frames(rows), db.frames(rows + 25), db.histories(rows), False)
            err = verify(prior, obs)
            print("adapter vs released get_action:", err, flush=True)
            if err["max_abs"] > 1e-3:
                raise RuntimeError("adapter mismatch")
            prior.meta.update(adapter_error=err)
        for split in args.splits:
            for s in EVAL_SEEDS if split == "official" else [42]:
                name = Path(f"results/{args.task}/intact_s{seed}_{split}_e{s}.json")
                print(name, flush=True)
                evaluate(
                    prior,
                    args.task,
                    split=split,
                    seed=s,
                    batch=args.batch or (5 if args.task in ("cube", "reacher") else 50),
                    record=name,
                )


if __name__ == "__main__":
    run()
