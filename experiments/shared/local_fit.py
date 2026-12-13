"""Teach movement on individual transitions before long interaction rollouts."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from fiber.shared.interaction import shape
from fiber.shared.local import Local, changes, previous_motion
from fiber.shared.roles import Roles, choose, pose, tapped

from .data import check, digest
from .plain import DEFAULT, SEEDS
from .roles import Data


def objective(net, roles, example, span, align):
    colors, h, u = example
    b = len(u)
    with torch.no_grad():
        start = colors[:, 0]
        index = roles.identify(start)
        pair = choose(colors, index)
        simple = pose(pair)
        context = shape(pair[:, 0])
        context_all = context[:, None].expand(-1, 25, -1)
        scale = context_all[..., :1].clamp_min(0.09)
        steps = tapped(h, u) @ roles.kernel(start)
        trust = roles.confidence(start)
        visible = (pair[..., 0] > 1.5).all(-1)
        weight = (0.025 + trust[:, None]) * (visible[:, 1:] & visible[:, :-1])
        norm = weight.mean().clamp_min(0.01)
        delta = torch.cat((scale.expand(-1, -1, 2), torch.ones_like(scale)), -1)
        measured = changes(simple) / delta
        earlier = previous_motion(simple)
        # Intermittently hide the previous effect without losing past commands.
        retain = (torch.rand_like(weight) > 0.3).float()[..., None]
        scene = simple[:, :-1]
        true = simple[:, 1:]
        anchor = scene[..., :2] + steps

    # Predict from the measured state and its own past, never the next state.
    _, motion, _ = net.step(scene, context_all, anchor, earlier * retain)
    err = F.smooth_l1_loss(motion / delta, measured, beta=0.035, reduction="none").sum(-1)
    active = 1 + 2.0 * (measured.norm(dim=-1) / 0.15).clamp_max(1)
    one = (weight * err * active).mean() / norm
    # Restart from an observation at each segment boundary. Later segments do
    # not receive learned activations or labels from neighboring segments.
    k = 25 // span
    init = scene[:, ::span]
    ctx = context[:, None].expand(-1, k, -1)
    positions = init[..., None, :2] + steps.reshape(b, k, span, 2).cumsum(-2)
    state, latent = net.rollout(init, ctx, positions, training=True)
    future = state.flatten(1, 2)
    xy = (future[..., 2:4] - true[..., 2:4]) / scale
    angle = future[..., 4:6] - true[..., 4:6]
    metric = (xy.square().sum(-1) + angle.square().sum(-1) + 0.0003).sqrt()
    distance = (weight * metric).mean() / norm
    coeff = torch.arange(1, span + 1, device=u.device).float().rsqrt().repeat(k)
    prefix = (weight * metric * coeff).mean() / norm
    cost = 2.5 * one + prefix + 0.12 * distance
    observed = net.encode(true, context_all)
    pred = F.smooth_l1_loss(latent.flatten(1, 2), observed, beta=0.25, reduction="none").mean(-1)
    prediction = (pred * weight).mean() / norm
    std = F.relu(0.4 - observed.flatten(0, 1).std(0)).mean()
    if align:
        cost = cost + 0.055 * prediction + 0.03 * std
    # A stationary forecast is a useful negative control in contact tasks.
    base = init[..., None, :].expand(-1, -1, span, -1).flatten(1, 2)
    dx = (base[..., 2:4] - true[..., 2:4]) / scale
    dr = base[..., 4:6] - true[..., 4:6]
    no_motion = (dx.square().sum(-1) + dr.square().sum(-1) + 0.0003).sqrt()
    fixed = (weight * no_motion).mean() / norm
    return cost, torch.stack((cost, one, distance, fixed, prediction, std)).detach()


def fit(seed, updates, batch, device, dest, align, graph, smoke, long=False):
    check(not graph or device == "cuda", "Graph device")
    check(not smoke or dest != DEFAULT, "Use scratch")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    variant = "local" if align else "velocity"
    if long:
        variant += "_long"
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / f"{variant}_{seed}.pt"
    check(not path.exists(), "Existing model")
    sources = ["fiber/shared/" + s + ".py" for s in ("interaction", "parts", "roles", "local")] + [
        "experiments/shared/" + s + ".py" for s in ("roles", "parts_cache", "local_fit")
    ]
    pins = {p: digest(p) for p in sources}
    anchor = DEFAULT / f"roles_{seed}.pt"
    cfg = torch.load(anchor, map_location="cpu", weights_only=True)
    data = Data(
        device,
        torch.load(DEFAULT / "shared_full_0.pt", map_location="cpu", weights_only=True)["data"],
    )
    check(cfg["signatures"] == data.sha, "Feature hashes")
    roles = Roles()
    roles.load_state_dict(cfg["model"], strict=True)
    roles = roles.to(device).requires_grad_(False).eval()
    net = Local().to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    size = sum(p.numel() for p in net.parameters())
    rate = 0.001 if long else 0.0008
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.003, fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, rate, updates, pct_start=0.1, cycle_momentum=False, final_div_factor=10.0
    )
    counter = torch.zeros(6, device=device)
    start = time.monotonic()
    history = []
    print("Train", variant, seed, size, flush=True)

    def step(span):
        opt.zero_grad(set_to_none=True)
        loss, stats = objective(net, roles, data.sample(batch), span, align)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        counter.add_(stats)

    n = 0
    for a, b, length in (
        (0, updates // 5, 1),
        (updates // 5, updates // 2, 5),
        (updates // 2, updates, 25 if long else 5),
    ):
        capture = None
        for i in range(a, b):
            if not graph or i - a < 6:
                step(length)
            else:
                if capture is None:
                    capture = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(capture):
                        step(length)
                capture.replay()
            opt.step()
            schedule.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()), list(net.parameters()), max(0.02, 1 / (i + 1))
                )
            k = i + 1
            if k - a in (1, 10, 100) or k == b or k % 500 == 0:
                row = (counter / (k - n)).tolist()
                check(all(abs(x) < 1e6 for x in row), "Nonfinite terms")
                seconds = round(time.monotonic() - start, 3)
                print("Step", k, length, [round(x, 5) for x in row], seconds, flush=True)
                history.append([k, length, row, seconds])
                counter.zero_()
                n = k
            if k == b or k % 4000 == 0:
                packet = dict(
                    variant=variant,
                    lr=rate,
                    horizon=25 if long else 5,
                    seed=seed,
                    step=i,
                    steps=updates,
                    bs=batch,
                    parameters=size,
                    model={key: value.cpu() for key, value in ema.state_dict().items()},
                    sources=pins,
                    attention=digest(anchor),
                    history=history,
                    small=smoke,
                    graph=graph,
                    torch=str(torch.__version__),
                )
                tmp = path.with_suffix(".part")
                torch.save(packet, tmp)
                tmp.replace(path)
        del capture


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=SEEDS, default=0)
    cli.add_argument("--updates", type=int, default=20000)
    cli.add_argument(
        "--long", action="store_true", help="Revisit the unstable 25-move development schedule"
    )
    cli.add_argument("--batch", type=int, default=320)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--dest", type=Path, default=DEFAULT)
    cli.add_argument("--no-code", action="store_false", dest="align")
    cli.add_argument("--no-graph", action="store_false", dest="graph")
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if args.graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.default_stream())
        with torch.cuda.stream(stream):
            fit(**vars(args))
        stream.synchronize()
    else:
        fit(**vars(args))
