"""Test the structured contact verifier under the registered feedback budget."""

import argparse

import torch

from fiber.data import EVAL_SEEDS
from fiber.evaluate import evaluate
from fiber.examine import VerifiedPush


def run(
    seeds,
    tag,
    splits,
    history,
    batch,
    commit,
    contact,
    limit,
    hidden,
    weight,
    temperature,
    efficiency,
    radius,
    coverage=False,
    **kwargs,
):
    schedules = {25: [25], 10: [25, 15, 10, 20, 10]}
    if "prospective" in splits:
        assert limit is None and seeds == [0, 42, 3072] and commit == 25
    for seed in seeds:
        cls = VerifiedPush
        if hidden or coverage:
            from fiber.posterior import PosteriorPush

            kwargs.update(
                hidden=hidden.format(seed=seed) if hidden else None,
                weight=0.0 if coverage else weight,
                temperature=temperature,
                efficiency=efficiency,
                radius=radius,
            )
            cls = PosteriorPush
        predictor = cls(
            f"models/push_{seed}.pt",
            contact.format(seed=seed),
            flow=f"models/path_{seed}.pt",
            schedule=schedules[commit],
            commit=commit,
            rate=1.0,
            sweep=True,
            risk=1.0,
            **kwargs,
        )
        for split in splits:
            for ev in EVAL_SEEDS if split == "official" else [42]:
                out = f"results/pusht/{tag}_s{seed}_{split}_e{ev}.json"
                print(out, flush=True)
                evaluate(
                    predictor,
                    "pusht",
                    split=split,
                    n=limit,
                    seed=ev,
                    d=25,
                    budget=50,
                    commit=commit,
                    history=history,
                    batch=batch,
                    record=out,
                    save_actions=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--tag", required=True)
    p.add_argument("--contact", default="models/contact_{seed}.pt")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--hidden", help="Optional learned missing-pusher density checkpoint")
    modes.add_argument(
        "--coverage",
        action="store_true",
        help="Use only the empirical border prior (sets density weight to zero)",
    )
    p.add_argument("--weight", type=float, default=0.8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--efficiency", type=float, default=1.0)
    p.add_argument("--radius", type=float, default=7.5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--iters", type=int, default=12)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--commit", type=int, choices=[25, 10], default=25)
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--limit", type=int)
    p.add_argument("--noise", type=float, default=0.5)
    p.add_argument("--blend", type=float, default=0.65)
    p.add_argument("--direct", action="store_true")
    p.add_argument("--no-history", dest="history", action="store_false")
    p.add_argument("--splits", nargs="+", default=["val"])
    torch.set_num_threads(2)
    run(**vars(p.parse_args()))
