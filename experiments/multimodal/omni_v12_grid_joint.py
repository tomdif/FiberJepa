"""Evaluate a visual gate plus the frozen Grid9 controller across all levels.

There is no level argument to the policy. The offline dynamics table is not
needed at inference. The direct student activates when the learned replay
appearance dictionary accounts for both persistent localized goal tokens.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_grid_compile as g
from .omni_v11_grid9_imagined_dagger import CARDINAL_5, LEVEL_FILES
from .omni_v11_grid9_latency import RealtimeGrid9
from .omni_v11_grid9_recovery import restore
from .omni_v12_grid_confirm import lock, reload


def select(goal, codes):
    tiles = g.tile_means(goal)
    error = np.square(tiles[:, None] - codes[None, :, None]).sum(3)
    return ((error < 1e-4).sum(2) == 1).all(1)


@torch.inference_mode()
def panel(policy, student, seed, n, route):
    from cleanjepa.worlds import Grid9PlanningWorld

    base = policy.base
    directions = torch.tensor(CARDINAL_5, dtype=torch.float32, device="cuda")
    results = {}
    for level in LEVEL_FILES:
        world = Grid9PlanningWorld(level, num_tasks=n, seed=seed)
        world.reset()
        read = lambda t: t.permute(0, 2, 3, 1).contiguous()
        goal = read(world.goal_frames())
        rgb = read(world.render())
        identity = g.hashlib.sha256(rgb.numpy().tobytes() + goal.numpy().tobytes()).hexdigest()
        mask = (
            torch.from_numpy(select(goal.numpy(), student.code))
            if route
            else torch.zeros(n, dtype=torch.bool)
        )
        # Only deploy the background controller on non-routed observations.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if (~mask).any():
                pg = base.encoder(goal.cuda()).float()
                p = base.encoder(rgb.cuda()).float()
                hist = p[:, None].repeat(1, base.hist_len, 1, 1)
                acts = torch.zeros(n, base.hist_len - 1, 2, device="cuda")
        solved = world.success().clone()
        hits = torch.zeros(n, dtype=torch.int32)
        if solved.any():
            raise ValueError("initial success")
        for t in range(25):
            active = ~solved
            if not active.any():
                break
            take = active & mask
            regular = active & ~mask
            cmd = torch.zeros(n, 2)
            if take.any():
                cmd[take] = torch.from_numpy(student(rgb[take].numpy(), goal[take].numpy()))
            if regular.any():
                i = regular.nonzero(as_tuple=True)[0].cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ctx = base.encode_history(hist[i], acts[i]).float()
                    _, logits = policy.forward_logits(hist[i, -1], pg[i], ctx)
                cmd[regular] = directions[logits.argmax(-1)].cpu()
            executed = world.step(cmd, active)
            rgb = read(world.render())
            if regular.any():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = base.encoder(rgb[regular].cuda()).float()
                hist[i] = torch.cat([hist[i, 1:], z[:, None]], dim=1)
                acts[i] = torch.cat([acts[i, 1:], executed[regular, None].cuda()], dim=1)
            solved |= world.success()
            hits[active & solved] = t + 1
        results[level] = dict(
            wins=int(solved.sum()),
            routed=int(mask.sum()),
            n=n,
            seed=seed,
            identity=identity,
            hits=hits.tolist(),
        )
    print(seed, route, [(k, s["wins"], s["routed"]) for k, s in results.items()], flush=True)
    return results


@torch.inference_mode()
def latency(policy, student):
    from cleanjepa.worlds import Grid9PlanningWorld

    samples = []
    for level in LEVEL_FILES:
        w = Grid9PlanningWorld(level, num_tasks=12, seed=729101)
        w.reset()
        rgb = w.render().permute(0, 2, 3, 1).contiguous()
        goal = w.goal_frames().permute(0, 2, 3, 1).contiguous()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pg = policy.base.encoder(goal.cuda()).float()
            p = policy.base.encoder(rgb.cuda()).float()
        hist = p[:, None].repeat(1, policy.base.hist_len, 1, 1)
        actions = torch.zeros(len(p), policy.base.hist_len - 1, 2, device="cuda")
        for i in range(len(rgb)):
            samples.append(
                (
                    (rgb[i : i + 1], pg[i : i + 1], hist[i : i + 1], actions[i : i + 1]),
                    goal[i : i + 1].numpy(),
                )
            )
    graph = RealtimeGrid9(policy, samples[0][0])
    times = []
    for j in range(792):
        sample, im = samples[j % len(samples)]
        start = time.perf_counter_ns()
        if select(im, student.code)[0]:
            out = student(sample[0].numpy(), im)[0]
        else:
            out = graph.act(*sample)[0]
        if j >= 72:
            times.append((time.perf_counter_ns() - start) * 1e-6)
        if out.shape != (2,) or not np.isfinite(out).all():
            raise ValueError("invalid action")
    return dict(
        samples=times,
        p95_ms=float(np.quantile(times, 0.95)),
        p50_ms=float(np.median(times)),
        gpu=torch.cuda.get_device_name(),
        cached_history=True,
        cached_ordinary_goal=True,
    )


def run():
    sys.path.insert(0, "/root/CleanJepa")
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.14)
    root = Path("results/multimodal/omni_v12/grid9")
    out = root / "joint_v1"
    out.mkdir(exist_ok=True)
    controls = Path("models/multimodal/grid9_recovery")
    fits = [(0, 3072), (42, 3073), (3072, 3074)]
    panels = {"fresh": (1532219, 200), "standard": (0, 50)}
    weights = {str(k): g.sha(controls / f"recovered_s{k}.pt") for k, s in fits}
    lock(
        out / "plan.json",
        dict(
            fits=[list(p) for p in fits],
            panels={k: list(p) for k, p in panels.items()},
            sources={
                p: g.sha(Path(__file__).with_name("omni_v" + p + ".py"))
                for p in [
                    "12_grid_compile",
                    "12_grid_confirm",
                    "12_grid_joint",
                    "11_grid9_recovery",
                    "11_grid9_latency",
                ]
            },
            specialist=json.loads((root / "locked_v1/weights.json").read_text()),
            previous=weights,
            budget=25,
            primary="fresh macro, all six levels; report per-level SR and cached inference separately",
        ),
    )
    for fit, s in fits:
        prev = controls / f"recovered_s{fit}.pt"
        if (
            weights[str(fit)]
            != json.loads(
                (Path("results/multimodal/omni_v11/grid9_recovery") / f"recovery_s{fit}.json").read_text()
            )["ckpt_sha256"]
        ):
            raise ValueError("Unknown prior")
        policy = restore(prev).cuda()
        student = reload(root / f"locked_v1/s{s}")["student"]
        for name, (seed, n) in panels.items():
            target = out / f"{name}_{s}.json"
            if target.exists():
                continue
            before = panel(policy, student, seed, n, False)
            after = panel(policy, student, seed, n, True)
            if any(before[k]["identity"] != after[k]["identity"] for k in after):
                raise ValueError("not paired")
            g.save(dict(prior=before, routed=after), target)
        tm = latency(policy, student)
        print(s, "p95", tm["p95_ms"], flush=True)
        g.save(tm, out / f"timing_{s}.json")


if __name__ == "__main__":
    run()
