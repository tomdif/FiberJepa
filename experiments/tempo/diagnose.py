"""Branch from frozen development states with every proposal in the recorded search.

This is a retrospective simulator audit. A controller can never query this code.
The diagnostic must reproduce each original action from the logged images
before it has permission to evaluate the alternative futures. The outcome of
an alternative is entry, not a ten-step hold. It measures available paths.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.contour.design import DEV
from experiments.replication.design import COUNT, Body, Camera, errors, generate
from experiments.replication.run import Inputs, score
from experiments.transfer.design import ANGLE, POSITION
from experiments.transfer.records import require
from experiments.transfer.run import replay
from experiments.transfer.scene import Renderer, Simulator
from fiber.contour.controller import ContourPolicy
from fiber.contour.search import DeadlineSearch
from fiber.pro.policy import Packed
from fiber.pro.search import error

from .guided import Guided
from .pilots import ROOT

ENTRY = 16
OUTPUT = Path("results/tempo-diagnosis")


class Recorder:
    def __init__(self, model, *args):
        super().__init__(model, *args)
        shape = (COUNT, self.iters, self.n)
        self.plans = torch.empty((*shape, self.h, 2), device=self.device)
        self.pred = torch.empty((*shape, self.h, 6), device=self.device)
        self.costs = torch.empty(shape, device=self.device)
        self.top = torch.empty(COUNT, dtype=torch.long, device=self.device)
        original = model.rollout

        def peek(x, a):
            y = original(x, a)
            self.pred[:, self.round].copy_(y[..., :6].view(COUNT, self.n, self.h, 6))
            return y

        model.rollout = peek

    def __call__(self, x, g, warm, scale):
        self.round = 0
        output = super().__call__(x, g, warm, scale)
        # Match the final top-k tie convention, including exact repeated plans.
        rank = self.costs[:, -1].contiguous().topk(self.keep, 1, largest=False)
        self.top.copy_(rank.indices[:, 0] + self.n)
        return output

    def cost(self, x, g, a, scale):
        result = super().cost(x, g, a, scale)
        self.plans[:, self.round].copy_(a)
        self.costs[:, self.round].copy_(result)
        self.round += 1
        return result


class Instrument(Recorder, DeadlineSearch):
    pass


class GuidedInstrument(Recorder, Guided):
    pass


def first(bits, dim=-1):
    return torch.where(bits.any(dim), bits.to(torch.int32).argmax(dim) + 1, -1)


def at(array, index):
    return array.gather(1, index[:, None]).squeeze(1)


def branch(s, state, scene, target, goal, count):
    steps = min(count, s.h)
    pred = s.pred.flatten(1, 2)[:, :, :steps]
    dist, theta = error(pred, goal[:, None, None])
    anticipated = first((dist <= POSITION * 224 / 512) & (theta <= ANGLE))
    plans = s.plans.flatten(1, 2)
    population = plans.shape[1]
    p, v, q = (x.repeat_interleave(population, dim=0) for x in state)
    truth = []
    for t in range(steps):
        p, v, q = scene.step(p, v, q, plans[:, :, t].reshape(-1, 2))
        truth.append(torch.cat((p, q), 1))
    y = torch.stack(truth, 1).view(COUNT, population, steps, 5)
    # Use double precision for the diagnostic. Angle differences are wrapped.
    a = y[..., 4].double()
    cx, cy = scene.body.com
    shift = torch.stack((cx * a.cos() - cy * a.sin(), cx * a.sin() + cy * a.cos()), -1)
    center = y[..., 2:4].double() + shift
    diff = torch.cat((center, a[..., None]), -1) - target[:, None, None]
    distance = diff[:, :, :, :2].norm(dim=-1)
    a = diff[..., 2]
    angle = torch.atan2(a.sin(), a.cos()).abs()
    entry = first((distance <= POSITION) & (angle <= ANGLE))
    joint = torch.maximum(distance / POSITION, angle / ANGLE)
    best = joint.amin(-1)
    estimated = torch.maximum(dist / (POSITION * 224 / 512), theta / ANGLE).amin(-1)
    # Post hoc diagnostics only. Ties are assigned the lowest possible rank.
    ranks = s.costs.flatten(1, 2)
    cheapest = torch.where(entry > 0, ranks, torch.inf).amin(1, keepdim=True)
    rank = (ranks < cheapest).sum(1) + 1
    pp = pred[..., 2:4].double()
    yy = (center + 0.5) * (224 / 512) - 0.5
    pos_err = (pp - yy).norm(dim=-1) * 512 / 224
    yaw = torch.atan2(pred[..., 5], pred[..., 4]).double() - y[..., 4].double()
    yaw_err = torch.atan2(yaw.sin(), yaw.cos()).abs().rad2deg()
    return dict(
        available=(entry > 0).sum(1),
        anticipated=(anticipated > 0).sum(1),
        both=((entry > 0) & (anticipated > 0)).sum(1),
        first_rank=rank,
        selected_entry=at(entry, s.top),
        selected_expected=at(anticipated, s.top),
        best_true=best.amin(1),
        best_estimate=estimated.amin(1),
        chosen_true=at(best, s.top),
        chosen_estimate=at(estimated, s.top),
        position_error_1=at(pos_err[..., 0], s.top),
        angle_error_1=at(yaw_err[..., 0], s.top),
        position_error_4=at(pos_err[..., min(steps, 4) - 1], s.top),
        angle_error_4=at(yaw_err[..., min(steps, 4) - 1], s.top),
    )


@torch.no_grad()
def diagnose(tag, seed, draw, limit):
    torch.set_num_threads(2)
    settings, cases = generate(draw, dict(DEV)[draw])
    limit = limit or len(settings)
    name, *options = tag.split("-")
    kind = options.pop() if options and options[-1] in ("smooth", "chord", "static") else "fiber"
    folder = f"{draw}_{tag}_s{seed}"
    model = ContourPolicy(
        COUNT,
        "cuda",
        f"models/{name}_{seed}.pt",
        method=kind,
        rectify=False,
        graph=False,
    )
    if options:
        require(
            "value" in options and "branch" in options and "project" not in options,
            "Unsupported generator",
        )
        probe = GuidedInstrument(model.model, tuple(options), kind, seed)
    else:
        probe = Instrument(model.model, kind)
    model.search = probe
    model.solver = Packed(probe, COUNT, True)
    dest = OUTPUT / folder
    dest.mkdir(parents=True, exist_ok=True)
    for j, (setting, tasks) in enumerate(zip(settings[:limit], cases[:limit], strict=True)):
        endfile = dest / f"trial{j:02d}.npz"
        if endfile.exists():
            continue
        body = Body(**setting["body"])
        sim = Simulator(body, COUNT, "cuda")
        eye = Renderer(body, Camera(**setting["camera"]), "cuda")
        with np.load(ROOT / folder / f"trial{j:02d}.npz", allow_pickle=False) as f:
            x = dict(f)
        replay(sim, tasks, x)
        grades = score(tasks, body, x)
        require(all(np.array_equal(v, x[k]) for k, v in grades.items()), "Recorded grades")
        target = torch.as_tensor(tasks[:, 1, 2:], dtype=torch.float64, device="cuda")
        p, _, q = sim.scene(tasks[:, 1])
        policy = Inputs(model, "rectified", setting["rng"])
        policy.reset(eye.render(p, q))
        state = sim.scene(tasks[:, 0])
        seen = []
        for tick in range(ENTRY):
            p, v, q = state
            command = policy.act(eye.render(p, q))
            require(
                np.array_equal(command.cpu().numpy(), x["actions"][:, tick]),
                f"Policy mismatch {j} {tick}",
            )
            seq = probe.plans.flatten(1, 2)
            u = seq[torch.arange(COUNT, device="cuda"), probe.top, 0]
            require(
                torch.equal(torch.where(model.braking[:, None], command, u), command),
                "Selected command",
            )
            seen.append(branch(probe, state, sim, target, model.goal, ENTRY - tick))
            state = sim.step(p, v, q, command)
        report = {k: torch.stack([r[k] for r in seen], 1).cpu().numpy() for k in seen[0]}
        d, theta = errors(tasks, body, x["pose"])
        solved = x["hold"] > 0
        with endfile.open("xb") as f:
            np.savez_compressed(
                f,
                **report,
                brake=x["brake"][:, :ENTRY],
                first=x["first"],
                hold=x["hold"],
                d16=d[:, 15],
                ang16=np.degrees(theta[:, 15]),
            )
        possible = (report["available"] > 0).any(1)
        print(
            j,
            "holds",
            solved.sum(),
            "misses with a feasible entry",
            int((~solved & possible).sum()),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--draw", type=int, choices=dict(DEV), default=572923)
    p.add_argument("--limit", type=int)
    diagnose(**vars(p.parse_args()))
