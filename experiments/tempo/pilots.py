"""Run new search ideas only on the engineering samples."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.contour.design import DEV
from experiments.contour.run import episode
from experiments.replication.design import COUNT, Body, Camera, errors, generate
from experiments.replication.run import score
from experiments.transfer.records import require
from experiments.transfer.scene import Renderer, Simulator
from fiber.contour.controller import ContourPolicy

ROOT = Path("results/tempo-dev")


def make(tag, seed):
    name, *options = tag.split("-")
    method = options.pop() if options and options[-1] in ("static", "smooth", "chord") else "fiber"
    if "cadence" in options:
        from .cadence import cadence

        return cadence(name, tuple(options), seed, method)
    if "release" in options:
        from fiber.tempo.controller import TempoPolicy

        return TempoPolicy(
            COUNT,
            "cuda",
            seed=seed,
            predictor=name,
            method=method,
            rectify=False,
            use_flow="noflow" not in options,
            use_clock="noclock" not in options,
            waypoints="direct" not in options,
            branch="single" not in options,
            learned_branch="nosplice" not in options,
        )
    if not options:
        return ContourPolicy(
            COUNT, "cuda", f"models/{name}_{seed}.pt", method=method, rectify=False
        )
    if "timed" in options:
        from .condition import conditioned

        return conditioned(name, tuple(options), seed, method)
    if "exchange" in options:
        from .exchange import exchanged

        return exchanged(name, tuple(options), seed, method)
    if set(options) & {"drive", "through", "clear", "safe", "coastline", "twin", "average"}:
        from .drive import drive

        return drive(name, tuple(options), seed, method)
    if set(options) & {
        "burst",
        "punch",
        "compress",
        "slope",
        "stall",
        "reclock",
        "redraw",
        "pupil",
        "newclock",
        "newflow",
        "school",
    }:
        from .racing import racing

        return racing(name, tuple(options), seed, method)
    if "flow" in options or "value" in options:
        from .guided import policy_for

        return policy_for(name, tuple(options), seed, method)
    from .planner import extended

    return extended(name, tuple(options), seed, method)


@torch.no_grad()
def sweep(arms, draw, seed, n, save):
    limit = dict(DEV)[draw]
    n = n or limit
    require(1 <= n <= limit, "Use a development draw")
    settings, tasks = generate(draw, n)
    torch.set_num_threads(2)
    shared = {}
    for tag in arms:
        clock = time.monotonic()
        policy = make(tag, seed)
        folder = ROOT / f"{draw}_{tag}_s{seed}"
        if save:
            folder.mkdir(parents=True, exist_ok=True)
        hist = []
        for j, (setting, cases) in enumerate(zip(settings, tasks, strict=True)):
            file = folder / f"trial{j:02d}.npz"
            body = Body(**setting["body"])
            sim = Simulator(body, COUNT, "cuda")
            eye = Renderer(body, Camera(**setting["camera"]), "cuda")
            first, aligned, r = episode(policy, sim, eye, cases, setting["rng"])
            require(
                shared.setdefault(j, (first, aligned)) == (first, aligned),
                "Input or random stream mismatch",
            )
            out = score(cases, body, r)
            dist, angle = errors(cases, body, r["pose"])
            hist.append(
                [
                    out["solved"],
                    sum(i > 0 for i in out["first"]),
                    dist[:, 15].mean(),
                    np.degrees(angle[:, 15]).mean(),
                ]
            )
            if save:
                if file.exists():
                    with np.load(file, allow_pickle=False) as old:
                        require(
                            all(np.array_equal(v, old[k]) for k, v in {**r, **out}.items()),
                            f"Different trajectory for {file}",
                        )
                else:
                    with file.open("xb") as f:
                        np.savez_compressed(f, **r, **out)
        h = np.array(hist)
        print(
            f"{tag} s{seed} draw{draw} {int(h[:, 0].sum())}/{n * COUNT} {h[:, 0].mean() * 100 / COUNT:.2f}% entered {h[:, 1].mean() * 100 / COUNT:.2f}% distance {h[:, 2].mean():.2f} angle {h[:, 3].mean():.2f} elapsed {time.monotonic() - clock:.2f}",
            flush=True,
        )
        del policy
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arms", nargs="+")
    p.add_argument("--n", type=int)
    p.add_argument("--draw", type=int, choices=dict(DEV), default=572923)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", action="store_true")
    sweep(**vars(p.parse_args()))
