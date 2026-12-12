import argparse

import torch

from fiber.bridge import BridgePolicy
from fiber.data import EVAL_SEEDS
from fiber.evaluate import evaluate


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--device", default="cpu")
    p.add_argument("--n", type=int, default=160)
    p.add_argument("--iters", type=int, default=9)
    p.add_argument("--schedule", type=int, nargs="+", default=[30, 20, 10])
    p.add_argument("--slack", type=float, default=2.0)
    p.add_argument("--penalty", type=float, default=0.10)
    p.add_argument("--rate", type=float, default=0.0)
    p.add_argument("--risk", type=float, default=0.0)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--startup", type=float, default=1.6)
    p.add_argument("--bound", type=float, default=1.0)
    p.add_argument("--no-warm", action="store_false", dest="warm")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--commit", type=int, default=10)
    p.add_argument("--offset", type=int, default=75)
    p.add_argument("--budget", type=int, default=90)
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--limit", type=int)
    p.add_argument("--tag", required=True)
    p.add_argument("--splits", nargs="+", default=["val"])
    p.add_argument("--history", action="store_true")
    p.add_argument("--population", action="store_true")
    p.add_argument("--flow")
    p.add_argument("--flow-steps", type=int, default=7)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--explore", type=float, default=0.20)
    p.add_argument("--greedy", type=float, default=0.0)
    p.add_argument("--generations", type=int, default=0)
    p.add_argument("--save-actions", action="store_true")
    opt = p.parse_args()
    torch.set_num_threads(2)
    opts = {
        k: v
        for k, v in vars(opt).items()
        if k
        not in (
            "seeds",
            "offset",
            "budget",
            "history",
            "batch",
            "tag",
            "limit",
            "splits",
            "population",
            "flow",
            "save_actions",
        )
    }
    for seed in opt.seeds:
        if opt.population or opt.flow:
            from fiber.population import PopulationPolicy

            flow = opt.flow.format(seed=seed) if opt.flow else None
            policy = PopulationPolicy(f"models/push_{seed}.pt", flow=flow, **opts)
        else:
            extra = ("temperature", "flow_steps", "explore", "greedy", "generations")
            policy = BridgePolicy(
                f"models/push_{seed}.pt", **{k: v for k, v in opts.items() if k not in extra}
            )
        for split in opt.splits:
            for ev in EVAL_SEEDS if split == "official" else [42]:
                out = f"results/pusht/{opt.tag}_s{seed}_{split}_e{ev}.json"
                print(out, flush=True)
                evaluate(
                    policy,
                    "pusht",
                    split=split,
                    n=opt.limit,
                    seed=ev,
                    d=opt.offset,
                    budget=opt.budget,
                    commit=opt.commit,
                    history=opt.history,
                    batch=opt.batch,
                    record=out,
                    save_actions=opt.save_actions,
                )


if __name__ == "__main__":
    run()
