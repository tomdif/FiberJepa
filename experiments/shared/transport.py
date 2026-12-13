"""Train a single local motion predictor on the same pooled RGB trajectories."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from fiber.shared.interaction import Interaction, response, shape
from fiber.shared.roles import Roles, choose, pose

from .data import check, digest
from .plain import DEFAULT, SEEDS
from .roles import Data


def loss(net, roles, batch, code_loss):
    x, h, u = batch
    with torch.no_grad():
        first = x[:, 0]
        identity = roles.identify(first)
        ctx = choose(x, identity)
        z = pose(ctx)
        context = shape(ctx[:, 0])
        start = z[:, 0]
        positions = response(start, h, u, roles.kernel(first))
        # Positions derived only from earlier controls. When a part goes out
        # of view, do not treat a missing centroid as ground truth at zero.
        valid = (ctx[..., 0] > 1.5).all(-1)
        valid = valid[:, 1:] & valid[:, :1]
        trust = roles.confidence(first)
        factor = valid.float() * (0.075 + trust[:, None])
        scale = context[:, :1].clamp_min(0.10)
        target = z[:, 1:]
    states, zpred = net.rollout(start, context, positions, training=True)
    diff = states - target
    travel = (diff[..., 2:4] / scale[:, None]).square().sum(-1)
    angle = diff[..., 4:6].square().sum(-1)
    loss = (travel + angle + 0.0004).sqrt()
    # Samples with a barely visible, unstable angle still inform translation.
    price = loss * factor
    unit = factor.mean().clamp_min(1e-3)
    time = torch.arange(1, 26, device=x.device, dtype=torch.float32).rsqrt()
    whole = price.mean() / unit
    prefix = (price * time).mean() / unit
    cost = 2.0 * prefix + 0.45 * whole
    goal = net.encode(target, context[:, None].expand(-1, u.shape[1], -1))
    latent = F.smooth_l1_loss(zpred, goal, reduction="none").mean(-1)
    latent = (latent * factor).mean() / unit
    spread = F.relu(0.45 - goal.flatten(0, 1).std(dim=0)).mean()
    if code_loss:
        cost = cost + 0.08 * latent + 0.04 * spread
    return cost, torch.stack((cost, prefix, whole, latent, spread, unit)).detach()


def train(seed, device, updates, batch, dest, graph, code_loss, small):
    check(not graph or device == "cuda", "Graph device")
    check(not small or dest != DEFAULT, "Use scratch")
    check(updates >= 100 and batch % 4 == 0, "Size")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    variant = "transport" if code_loss else "effects"
    path = dest / f"{variant}_{seed}.pt"
    check(not path.exists(), "Existing fit")
    dest.mkdir(parents=True, exist_ok=True)
    keys = ["fiber/shared/" + s + ".py" for s in ("roles", "interaction", "parts")]
    keys += ["experiments/shared/" + s + ".py" for s in ("roles", "transport", "parts_cache")]
    sources = {k: digest(k) for k in keys}
    data = Data(
        device,
        torch.load(DEFAULT / "shared_full_0.pt", map_location="cpu", weights_only=True)["data"],
    )
    weights = DEFAULT / f"roles_{seed}.pt"
    cfg = torch.load(weights, map_location="cpu", weights_only=True)
    check(cfg["signatures"] == data.sha, "Feature hashes")
    roles = Roles()
    roles.load_state_dict(cfg["model"], strict=True)
    roles = roles.eval().requires_grad_(False).to(device)
    net = Interaction().to(device)
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    size = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.002, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0015, updates, pct_start=0.06, cycle_momentum=False, final_div_factor=20.0
    )
    counter = torch.zeros(6, device=device)
    start = time.monotonic()
    stats = []
    print("Train", variant, seed, size, flush=True)

    def step():
        opt.zero_grad(set_to_none=True)
        objective, items = loss(net, roles, data.sample(batch), code_loss)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        counter.add_(items)

    capture = None
    previous = 0
    for i in range(updates):
        if not graph or i < 8:
            step()
        else:
            if capture is None:
                capture = torch.cuda.CUDAGraph()
                with torch.cuda.graph(capture):
                    step()
            capture.replay()
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), list(net.parameters()), max(0.02, 1 / (i + 1))
            )
        k = i + 1
        if k in (1, 10, 100, updates) or k % 500 == 0:
            row = (counter / (k - previous)).tolist()
            check(all(abs(v) < 1e6 for v in row), "Nonfinite terms")
            seconds = round(time.monotonic() - start, 3)
            print("Step", k, [round(x, 5) for x in row], seconds, flush=True)
            stats.append((k, row, seconds))
            previous = k
            counter.zero_()
        if k == updates or k % 4000 == 0:
            packet = dict(
                variant=variant,
                seed=seed,
                step=i,
                steps=updates,
                bs=batch,
                parameters=size,
                model={key: value.cpu() for key, value in ema.state_dict().items()},
                sources=sources,
                attention=digest(weights),
                history=stats,
                small=small,
                graph=graph,
                torch=str(torch.__version__),
            )
            tmp = path.with_suffix(".part")
            torch.save(packet, tmp)
            tmp.replace(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=SEEDS, default=0)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--updates", type=int, default=16000)
    cli.add_argument("--batch", type=int, default=384)
    cli.add_argument("--dest", type=Path, default=DEFAULT)
    cli.add_argument("--no-graph", action="store_false", dest="graph")
    cli.add_argument("--no-code", action="store_false", dest="code_loss")
    cli.add_argument("--small", action="store_true")
    args = cli.parse_args()
    if args.graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.default_stream())
        with torch.cuda.stream(stream):
            train(**vars(args))
        stream.synchronize()
    else:
        train(**vars(args))
