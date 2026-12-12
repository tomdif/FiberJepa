import argparse
from pathlib import Path

import torch

from fiber.data import SEEDS
from fiber.hbench import evaluate_h
from fiber.neural import NeuralPolicy


def build_policy(task, seed, device, horizon=4, strength=None, iters=2, n=64, direct=False):
    if task == "cube":
        file = Path(f"models/neural_cube_{seed}.pt")
        ck = torch.load(file, map_location="cpu", weights_only=True)
        assert ck["step"] == ck["steps"] - 1
        policy = NeuralPolicy(file, device, horizon, 0.6 if strength is None else strength, iters)
    elif task == "pusht":
        from fiber.population import PopulationPolicy

        policy = PopulationPolicy(
            f"models/push_{seed}.pt",
            device=device,
            n=256,
            iters=12,
            schedule=(50, 40, 30, 20, 10, 40, 30, 20, 10),
            commit=10,
            sweep=True,
            rate=1.0,
            flow=f"models/path_{seed}.pt",
        )
    elif task == "ant":
        from fiber.ant import AntPolicy

        policy = AntPolicy(
            f"models/gait_{seed}.pt",
            device,
            n=n,
            strength=0.5 if strength is None else strength,
            direct=direct,
        )
    elif task == "fourroom":
        from fiber.grid import GridPolicy

        policy = GridPolicy(f"models/grid_fourroom_{seed}.pt")
    else:
        raise NotImplementedError(task)
    return policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["pusht", "cube", "fourroom", "ant"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=5)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--tag", default="fiber")
    p.add_argument("--save-actions", action="store_true")
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--iters", type=int, default=2)
    p.add_argument("--strength", type=float)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--direct", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    for seed in a.seeds:
        policy = build_policy(a.task, seed, a.device, a.horizon, a.strength, a.iters, a.n, a.direct)
        # H-JEPA reports paired planner/model seeds. Our models keep
        # the three preregistered seeds and use paired evaluation seeds.
        out = Path(f"results/hjepa/{a.task}/{a.tag}_s{seed}.json")
        evaluate_h(policy, a.task, seed=seed, batch=a.batch, record=out, save=a.save_actions)


if __name__ == "__main__":
    main()
