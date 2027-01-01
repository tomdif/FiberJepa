"""Train Fiber-INTACT-Horizon on multi-distance image goals with projected 11-source rehearsal."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiber.multimodal import load_checkpoint
from fiber.multimodal.signals import CHANNELS
from fiberjepa import horizon

from . import continual, goal_learning, objective, storage, streams, train
from .download import digest
from .robot_data import ensure

DISTANCES = (1, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32)
MAX_D = 32.0
PRACTICE_MIX = ("pusht", "pusht", "cube", "cube", "tworoom", "reacher", "libero", "cria")


def pinball(pred: torch.Tensor, target: torch.Tensor, tau: float = 0.25) -> torch.Tensor:
    diff = target - pred
    return torch.maximum(tau * diff, (tau - 1.0) * diff).mean()


def pad_plan(plan: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad [B, 8, A] action chunk to [B, 8, CHANNELS] and return [B, CHANNELS] active mask."""
    b, t, a = plan.shape
    padded = plan.new_zeros((b, t, CHANNELS))
    padded[:, :, :a] = plan
    mask = plan.new_zeros((b, CHANNELS))
    mask[:, :a] = 1.0
    return padded, mask


def shift_equivariance(model, rgb_u8: torch.Tensor, kp_orig: torch.Tensor, g: torch.Generator):
    """Force 8x8 SpatialKeypoints to track physical image content under pixel shifts."""
    b = len(rgb_u8)
    dy = torch.randint(-4, 5, (b,), device=rgb_u8.device, generator=g)
    dx = torch.randint(-4, 5, (b,), device=rgb_u8.device, generator=g)
    # Build shifted crops via pad + gather (fast, exact integer shift, reflect-padded)
    x = rgb_u8.permute(0, 3, 1, 2).float()
    xp = F.pad(x, (4, 4, 4, 4), mode="replicate")
    # Uniform batch shift per sub-chunk for max GPU efficiency (4 shifts across batch)
    chunks = 4
    cs = b // chunks
    shifted_list = []
    shift_xy = []
    for c in range(chunks):
        s_dy = int(dy[c].item())
        s_dx = int(dx[c].item())
        y0, x0 = 4 - s_dy, 4 - s_dx
        sub = xp[c * cs : (c + 1) * cs, :, y0 : y0 + 64, x0 : x0 + 64]
        shifted_list.append(sub.permute(0, 2, 3, 1).byte())
        shift_xy.append((s_dx / 32.0, s_dy / 32.0))
    shifted = torch.cat(shifted_list, dim=0)
    kp_sh = model.horizon.kp(horizon.extract_rgb_8x8(model, shifted))
    k = model.horizon.keypoints
    target = kp_orig.detach().clone()
    for c, (sx, sy) in enumerate(shift_xy):
        target[c * cs : (c + 1) * cs, :k] = (target[c * cs : (c + 1) * cs, :k] + sx).clamp(-1, 1)
        target[c * cs : (c + 1) * cs, k:] = (target[c * cs : (c + 1) * cs, k:] + sy).clamp(-1, 1)
    return F.smooth_l1_loss(kp_sh, target, beta=0.05)


def sample_horizon_batch(ds, rows, offset: int, batch: int, g: torch.Generator):
    """Sample (t, t+8, t+16, t+offset) frames and (plan_0..7, plan_8..15) action chunks."""
    ensure(offset in DISTANCES and batch >= goal_learning.OPTIONS, "Bad sampling")
    r = rows[torch.randint(len(rows), (batch,), generator=g, device=rows.device)]
    view = ds.data["rgb"]
    cur = storage.select(view, r)
    f8 = storage.select(view, r + 8)
    f16 = storage.select(view, r + 16)
    des = f8 if offset == 8 else (f16 if offset == 16 else storage.select(view, r + offset))
    plan0 = streams.take(ds.data["action"], r, ds.command)  # [B, 8, A]
    plan1 = streams.take(ds.data["action"], r + 8, ds.command)  # [B, 8, A]
    return cur, f8, f16, des, plan0, plan1


def horizon_objective(model, cur, f8, f16, des, plan0, plan1, offset: int, g: torch.Generator):
    h = model.horizon
    b = len(cur)
    p0_pad, mask = pad_plan(plan0)
    p1_pad, _ = pad_plan(plan1)

    mem0, z0, kp0 = horizon.observe_with_kp(model, cur)
    mem8, z8, kp8 = horizon.observe_with_kp(model, f8)
    mem16, z16, _ = horizon.observe_with_kp(model, f16)
    if des is f8:
        memg, zg, kpg = mem8, z8, kp8
    elif des is f16:
        memg, zg, kpg = mem16, z16, h.kp(horizon.extract_rgb_8x8(model, f16))
    else:
        memg, zg, kpg = horizon.observe_with_kp(model, des)

    # 1. INTACT Asymmetric Dual-Intent Rectified Flow over full 8-step fiber basis
    # (a) Local physical transition (BOTH attached -> shapes z & keypoints for reachability!)
    ctx_local = h.context(z0, z8, mem0.slots, mem8.slots, kp0, kp8, mask)
    loss_flow_local = h.flow_loss(ctx_local, p0_pad, mask, generator=g)

    # (b) Multi-distance deployable goal (goal DETACHED -> zero-search deployment interface!)
    ctx_goal = h.context(z0, zg.detach(), mem0.slots, memg.slots.detach(), kp0, kpg.detach(), mask)
    loss_flow_goal = h.flow_loss(ctx_goal, p0_pad, mask, generator=g)

    # 2. Keep original inverse query sharp too (backward compatibility!)
    inv = model.inverse(
        mem0, memg, [("action", d) for d in goal_learning.DELAY], slot_differences=True, check=False
    )
    means = torch.stack([plan0[:, :d].mean(1) for d in goal_learning.DELAY], 1)
    est = inv.values[:, :, : plan0.size(-1)]
    loss_inv_orig = F.smooth_l1_loss(est, means, beta=0.1)

    # 3. Forward world model at t+8 + contrastive path ranking + fast 2-step latent rollout
    proposals = goal_learning.choices(plan0, g)
    forecast = model.candidates(mem0, [("rgb", 8)], proposals)
    vectors = forecast.latent[:, :, 0]
    fwd_cost, fwd_hit, _ = objective.match(vectors[:, 0], z8)
    path_cost, path_hit = goal_learning.contrast((vectors * z8[:, None]).sum(-1), proposals)

    # Fast latent-to-latent rollout (t->t+8->t+16) + temporal straightening
    z8_lat = h.step_latent(z0.detach(), p0_pad, mask)
    z16_lat = h.step_latent(z8_lat, p1_pad, mask)
    loss_lat_step = (
        (1.0 - (z8_lat * z8.detach()).sum(-1)).mean()
        + (1.0 - (z16_lat * z16.detach()).sum(-1)).mean()
        + 0.5 * (1.0 - (h.step_latent(vectors[:, 0], p1_pad, mask) * z16.detach()).sum(-1)).mean()
    )

    # 4. First-hit quantile time-to-go critic T_q(z_now, z_goal) + action-contrastive ranking
    # Pairs: self (d=0), local (d=8), goal (d=offset), post-step (d=max(0, offset-8)), neg (rolled)
    z_a = torch.cat((z0, z0, z0, z8, z0), dim=0).detach()
    z_b = torch.cat((z0, z8, zg, zg, torch.roll(zg, shifts=1, dims=0)), dim=0).detach()
    d_rem = max(0, offset - 8)
    d_tgt = torch.cat(
        (
            torch.zeros(b, device=z0.device),
            torch.full((b,), 8.0 / MAX_D, device=z0.device),
            torch.full((b,), offset / MAX_D, device=z0.device),
            torch.full((b,), d_rem / MAX_D, device=z0.device),
            torch.full((b,), 1.25, device=z0.device),
        )
    )
    reach_tgt = torch.cat((torch.ones(4 * b, device=z0.device), torch.zeros(b, device=z0.device)))
    pred_d, reach_logit = h.distance(z_a, z_b)
    # Train critic on BOTH true-plan pred8 AND wrong-plan pred8 so search rejects bad rollouts!
    zg_k = zg.detach()[:, None, :].expand_as(vectors)
    pred_d_all, _ = h.distance(
        vectors.detach().reshape(-1, vectors.size(-1)), zg_k.reshape(-1, zg.size(-1))
    )
    pred_d_all = pred_d_all.view(b, -1)  # [B, M] where 0 is true action plan
    # Margin proportional to action deviation from true plan0
    act_diff = (proposals[:, 1:] - proposals[:, :1]).square().mean((-2, -1)).sqrt()  # [B, M-1]
    rank_margin = (0.12 * act_diff).clamp(0.02, 0.25)
    loss_rank = F.relu(pred_d_all[:, :1] - pred_d_all[:, 1:] + rank_margin).mean()
    loss_critic = (
        pinball(pred_d[: 4 * b], d_tgt[: 4 * b], tau=0.25)
        + 0.5 * F.smooth_l1_loss(pred_d[4 * b :], d_tgt[4 * b :], beta=0.1)
        + 0.5 * pinball(pred_d_all[:, 0], d_tgt[3 * b : 4 * b], tau=0.25)
        + 0.75 * loss_rank
        + 0.25 * F.binary_cross_entropy_with_logits(reach_logit, reach_tgt)
    )

    # 5. Shift-equivariance on 8x8 SpatialKeypoints (pusht-kp-jepa)
    loss_shift = shift_equivariance(model, cur, kp0, g)

    loss = (
        2.5 * loss_flow_local
        + 2.5 * loss_flow_goal
        + 1.5 * loss_inv_orig
        + 0.25 * fwd_cost
        + 0.4 * path_cost
        + 1.0 * loss_lat_step
        + 1.5 * loss_critic
        + 0.5 * loss_shift
    )
    return loss, dict(
        goal_loss=loss,
        flow_local=loss_flow_local,
        flow_goal=loss_flow_goal,
        critic=loss_critic,
        lat_step=loss_lat_step,
        shift=loss_shift,
        fwd_hit=fwd_hit,
        path_hit=path_hit,
    )


def schedule(seed: int, steps: int):
    rng = np.random.default_rng([7813097, seed])
    templates = [(k, d) for d in DISTANCES for k in PRACTICE_MIX]
    choices = []
    while len(choices) < steps:
        for i in rng.permutation(len(templates)):
            choices.append(templates[i])
    return choices[:steps]


def _make_optimizer(model, device, lr: float, head_mult: float):
    base_d, base_n, head_d, head_n = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = name.startswith("horizon.")
        is_d = p.ndim >= 2 and not name.endswith(".bias")
        if is_head:
            (head_d if is_d else head_n).append(p)
        else:
            (base_d if is_d else base_n).append(p)
    groups = [
        {"params": base_d, "weight_decay": 0.01, "lr": lr, "mult": 1.0},
        {"params": base_n, "weight_decay": 0.0, "lr": lr, "mult": 1.0},
        {"params": head_d, "weight_decay": 0.01, "lr": lr * head_mult, "mult": head_mult},
        {"params": head_n, "weight_decay": 0.0, "lr": lr * head_mult, "mult": head_mult},
    ]
    kwargs = {"fused": True} if device.type == "cuda" else {}
    return torch.optim.AdamW([g for g in groups if g["params"]], betas=(0.9, 0.95), **kwargs)


def update(model, optimizer, sets, windows, old, aux, g, step, spec):
    device = g.device
    lr = train.schedule(step, spec["steps"], spec["lr"])
    params = list(model.parameters())
    for group in optimizer.param_groups:
        group["lr"] = lr * group.get("mult", 1.0)
    optimizer.zero_grad(set_to_none=True)
    context = dict(
        device_type=device.type, enabled=spec["precision"] == "bf16", dtype=torch.bfloat16
    )
    index = spec["seed"] * 10000019 + step
    g.manual_seed(index + 7305411)
    previous, side = old
    with torch.autocast(**context):
        rehearsal, _ = objective.batch_loss(
            model, sets[previous], spec["batch"], g, secondary=side, reciprocal=True
        )
    rehearsal.backward()
    stats = dict(old_loss=rehearsal.detach())
    source, d = aux
    first = continual.save_gradients(params)
    g.manual_seed(index + 313313)
    batch = sample_horizon_batch(sets[source], windows[source], d, spec["batch"], g)
    with torch.autocast(**context):
        loss, values = horizon_objective(model, *batch, d, g)
    loss.backward()
    stats.update({k: v.detach() for k, v in values.items()})
    grad = continual.install(params, first, project=True)
    stats["goal_norm"] = grad.pop("caption_norm")
    stats.update(grad)
    vals = torch.stack(list(stats.values())).float().tolist()
    ensure(all(math.isfinite(x) for x in vals), f"Nonfinite at step {step + 1}")
    optimizer.step()
    return dict(
        step=step + 1,
        lr=lr,
        source=previous,
        practice=source,
        distance=d,
        **dict(zip(stats, vals, strict=True)),
    )


def run(a):
    device = torch.device(a.device)
    train.setup(device, a.seed)
    out = a.output / (a.name + ".pt")
    log = a.logs / (a.name + ".json")
    ensure(not out.exists() and not log.exists(), "Output already exists")
    pack = load_checkpoint(a.parent, device=device, sha256=a.sha256)
    sets = continual.replay(a, pack, device)
    windows = {k: goal_learning.eligible(sets[k]) for k in goal_learning.SOURCES}
    old = train.order(a.seed + 78615, a.steps, list(sets))
    new = schedule(a.seed, a.steps)
    spec = dict(
        parent=pack.info["sha256"],
        steps=a.steps,
        seed=a.seed,
        batch=a.batch,
        lr=a.lr,
        precision=a.precision,
        keypoints=a.keypoints,
        hidden=a.hidden,
        head_lr_mult=a.head_lr_mult,
        horizon_code=digest(Path(horizon.__file__)),
        trainer=digest(Path(__file__)),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    )
    model = horizon.add(pack.model, keypoints=a.keypoints, hidden=a.hidden).train()
    for stem in (model.encoder.sensors.rgb, model.encoder.sensors.audio):
        stem.to(memory_format=torch.channels_last)
    optimizer = _make_optimizer(model, device, a.lr, a.head_lr_mult)
    generator = torch.Generator(device=device)
    print(
        a.name,
        sum(p.numel() for p in model.parameters()),
        {k: len(v) for k, v in windows.items()},
        flush=True,
    )
    origin = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    history = []
    for i in range(a.steps):
        row = update(model, optimizer, sets, windows, old[i], new[i], generator, i, spec)
        history.append(row)
        j = i + 1
        if j % a.report == 0 or j in (1, 16, a.steps):
            block = history[max(0, j - a.report) :]
            avg = {
                k: round(float(np.mean([r[k] for r in block])), 4)
                for k in ("old_loss", "flow_local", "flow_goal", "critic", "lat_step", "path_hit")
            }
            peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0
            print(
                f"step {j} {avg} s/step {(time.perf_counter() - origin) / j:.4f} peak_GiB {peak:.3f}",
                flush=True,
            )
    raw = torch.load(a.parent, map_location="cpu", weights_only=True)
    raw.update(**horizon.state(model), horizon_fit=spec)
    train.store(out, raw)
    check = horizon.load(out)
    ensure(check.calibration == pack.calibration, "Reload calibration mismatch")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        json.dumps(
            dict(
                checkpoint=check.info["sha256"], count=check.info["count"], spec=spec, trace=history
            )
        )
        + "\n"
    )
    print("Complete", out, check.info["sha256"], "params", check.info["count"], flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--sha256")
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--media-cache", type=Path)
    p.add_argument("--output", type=Path, default=Path("models/multimodal"))
    p.add_argument("--logs", type=Path, default=Path("results/multimodal/horizon_fit"))
    p.add_argument("--steps", type=int, default=14000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--head-lr-mult", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--report", type=int, default=256)
    p.add_argument("--keypoints", type=int, default=24)
    p.add_argument("--hidden", type=int, default=320)
    p.add_argument("--mode", default="projected")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
