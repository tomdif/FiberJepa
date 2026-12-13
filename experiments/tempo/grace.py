"""Experiments that protect the first contact plan and reconsider a late arrival."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.contour.design import DEV
from experiments.replication.design import COUNT, Body, Camera, generate
from experiments.transfer.records import require
from fiber.pro.policy import Packed
from fiber.pro.search import error
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.features import encode
from fiber.tempo.recovery import Extend
from fiber.tempo.search import TempoSearch

from .development import BASE, pilot
from .fallback import Adaptive
from .pacing import CAPS, episode, verify

ROOT = Path("results/tempo-grace")
AFTER = {"five": 5, "three": 3, "one": 1, "slack": 0, "guard": -1, "continuation": 14}
DRAWS = (572923, 33460029)


def choose(nominal, near, delay, prob=None):
    """Pick a lookahead for each observation, measured from the original move 16.

    nom = 0 is the first observation after move 16. Keep checking for a
    borderline hold until the strict budget runs out. All rows always run
    all 384 proposals and execute a command. No simulator events are inputs.
    """
    base = nominal.expand(len(near), 1)
    original = (base > 0) | (near.reshape(-1, 1) & (base > -9))
    rolling = torch.full_like(base, 14.0)
    if delay == 14:
        extra = rolling
    elif delay > 0:
        # Try for an entry by the short extension. Then allow up to five
        # extra steps in total before returning to a rolling horizon.
        extra = torch.where(base + delay > 0, base + delay, base + 5)
    else:
        # Earlier small windows are useful if the deadline predictor says
        # that they have a reasonable chance of success.
        front = prob >= (0.4 if delay == 0 else 0.12)
        horizon = torch.where(
            front.any(-1, keepdim=True), front.long().argmax(-1, keepdim=True) + 1, 17
        )
        extra = horizon.float().minimum(base + 5)
    return torch.where(original, base, torch.where(base > -5, extra, rolling))


class GraceSearch(Adaptive):
    def __call__(self, x, g, warm, scale):
        nominal = self.left
        d, a = error(x, g)
        near = (d <= 10.5) & (a < 0.40)
        prob = None
        if self.delay <= 0:
            prob = self.critic(encode(x, g, self.boxes(len(x)))).sigmoid()
        self.left = choose(nominal, near, self.delay, prob)
        try:
            return TempoSearch.__call__(self, x, g, warm, scale)
        finally:
            self.left = nominal


class Grace(Extend):
    """Start the clock again only when an image suggests that the hold was missed."""

    @torch.no_grad()
    def act(self, image):
        # Extend can adjust the clock. Preserve its edge routine and let
        # the search calculate the horizon from 16 minus the elapsed time.
        p = self.policy
        if p.tick >= self.final:
            raise RuntimeError("Episode finished")
        p.entry = 16
        correct = p.tick >= self.prefix
        u = p.act(image)
        if correct and self.rule is not None:
            u, self.override = self.rule.command(
                p.xyz, p.goal, p.geometry[:, 2:10], p.model.kernel, u, p.braking
            )
            p.warm.masked_fill_(self.override[:, None, None, None], 0)
            p.u = u
        return u


@torch.no_grad()
def make(tag, fit):
    p = TempoPolicy(COUNT, "cuda", seed=fit, rectify=False, graph=False)
    p.search = GraceSearch(p.model, p.search.flow, p.search.critic)
    p.search.delay = AFTER[tag]
    p.solver = Packed(p.search, COUNT, True)
    return Grace(p, prefix=16, corner=True)


@torch.no_grad()
def run(tags, draw, fit, directory, verify_only, factory=make):
    from experiments.transfer.scene import Renderer, Simulator

    tic = time.monotonic()
    torch.set_num_threads(2)
    settings, tasks = generate(draw, dict(DEV)[draw])
    print("Draw", draw, "fit", fit, "limits", CAPS, flush=True)
    for tag in tags:
        path = directory / pilot(draw, tag, fit)
        if not verify_only:
            path.mkdir(parents=True, exist_ok=True)
        model = None
        counts = np.zeros(len(CAPS), int)
        parity = np.zeros(3, int)
        for j, (s, rows) in enumerate(zip(settings, tasks, strict=True)):
            f = path / f"trial{j:02d}.npz"
            body = Body(**s["body"])
            sim = Simulator(body, COUNT, "cuda")
            if not f.exists():
                require(not verify_only, "Missing trial")
                if model is None:
                    model = factory(tag, fit)
                eye = Renderer(body, Camera(**s["camera"]), "cuda")
                data = episode(model, sim, eye, rows, s["rng"])
                with f.with_suffix(".part").open("xb") as out:
                    np.savez_compressed(out, **data)
                f.with_suffix(".part").replace(f)
            with np.load(f, allow_pickle=False) as fp:
                data = dict(fp)
            counts += verify(sim, rows, data)
            base = Path("results/tempo-dev") / pilot(draw, BASE, fit) / f.name
            with np.load(base, allow_pickle=False) as earlier:
                change = (earlier["actions"][:, :16] != data["actions"][:, :16]).any((1, 2))
                a = (earlier["hold"] > 0) & (earlier["hold"] <= 25)
                b = (data["hold"] > 0) & (data["hold"] <= 25)
                parity += [change.sum(), (b & ~a).sum(), (a & ~b).sum()]
        print(
            tag,
            counts.tolist(),
            "prefix, gain, loss",
            parity.tolist(),
            round(time.monotonic() - tic, 1),
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=list(AFTER))
    cli.add_argument("--draw", type=int, default=DRAWS[0], choices=DRAWS)
    cli.add_argument("--fit", type=int, default=0)
    cli.add_argument("--directory", type=Path, default=ROOT)
    cli.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()))
