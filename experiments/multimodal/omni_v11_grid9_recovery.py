"""Recover ordinary Grid9 performance with a train-replay motion gate on the goal embedding.

Neither level IDs nor simulator values enter the policy. Both experts use the same
frozen encoder, history and slots. This experiment only returns discrete actions.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .omni_v11_grid9_controls import ARM, HEADS, atomic_pt, pooled, sha
from .omni_v11_grid9_imagined_dagger import (
    GRID_SIDE,
    Grid9EntityFiberV2Cat,
    RelationalGrid9Policy,
    benchmark_rel_b1_latency,
    eval_rel_policy_panel,
)


class OrdinaryPolicy(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward_logits(self, p_cur, p_goal, h_ctx):
        return self.base.sys1_modes_and_cat(p_cur, p_goal, h_ctx)


PANELS = {
    "official_300": dict(num_tasks=50, seed=0),
    "fresh_600": dict(num_tasks=100, seed=100),
    "locked_l3_500": dict(num_tasks=500, seed=500, levels=("l3",)),
    "confirmation_600": dict(num_tasks=100, seed=20261218),
}


def fit_gate(features, target, seed):
    """Class-balanced logistic regression. Split by episode before flattening views."""
    y = target.float()
    if features.ndim != 3 or y.shape != (len(features),) or not torch.isfinite(features).all():
        raise ValueError("Expected finite [episode,view,feature] and [episode] labels")
    if not ((y == 0) | (y == 1)).all():
        raise ValueError("Binary targets required")
    ids = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed + 518))
    hold, fit = ids[: len(ids) // 10], ids[len(ids) // 10 :]
    x = features[fit].flatten(0, 1)
    labels = y[fit].repeat_interleave(features.size(1))
    if not 0 < labels.mean() < 1 or len(hold) == 0:
        raise ValueError("Need both classes in the training split and a nonempty validation set")
    mu, sd = x.mean(0), x.std(0).clamp_min(0.0001)
    x = (x - mu) / sd
    w = torch.zeros(x.shape[1], requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, bias], lr=0.01)
    weight = (1 - labels.mean()) / labels.mean()
    for _ in range(160):
        loss = (
            F.binary_cross_entropy_with_logits(x @ w + bias, labels, pos_weight=weight)
            + 0.01 * w.square().sum()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        beta = w / sd
        intercept = bias - mu @ beta
        z = features[hold] @ beta + intercept
        positive = y[hold].bool()[:, None].expand_as(z)
        diagnostics = dict(
            train_episodes=len(fit),
            train_positive=int(y[fit].sum()),
            held_episodes=len(hold),
            held_positive=int(y[hold].sum()),
            true_positive=int(((z >= 0) & positive).sum()),
            false_positive=int(((z >= 0) & ~positive).sum()),
            false_negative=int(((z < 0) & positive).sum()),
            true_negative=int(((z < 0) & ~positive).sum()),
        )
    return beta, intercept, diagnostics


class RecoveredPolicy(RelationalGrid9Policy):
    def __init__(self, base, dim=192):
        super().__init__(base, dim=dim)
        self.ordinary_conv = copy.deepcopy(base.sys1_conv)
        self.ordinary_cat = copy.deepcopy(base.sys1_cat_head)
        self.register_buffer("beta", torch.zeros(4 * dim))
        self.register_buffer("intercept", torch.zeros(1))

    def choose_push(self, p_goal):
        with torch.autocast(device_type=p_goal.device.type, enabled=False):
            return pooled(p_goal) @ self.beta + self.intercept >= 0

    def forward_logits(self, p_cur, p_goal, h_ctx):
        b = p_cur.shape[0]
        feat = (
            torch.cat((p_cur, p_goal, p_goal - p_cur), dim=-1)
            .transpose(1, 2)
            .reshape(b, -1, GRID_SIDE, GRID_SIDE)
        )
        g = self.base.sys1_conv(feat)
        u = self.ordinary_conv(feat)
        s0, c0, _ = self.base.slot_enc(p_cur)
        sg, cg, _ = self.base.slot_enc(p_goal)
        ctx = self.ctx_proj(torch.cat((g.float(), h_ctx.float()), dim=-1))
        rel = self.rel_head(s0.float(), c0.float(), sg.float(), cg.float(), ctx.float())
        ent = torch.cat((s0.mean(1), sg.mean(1), c0.flatten(1), cg.flatten(1)), dim=-1).to(g.dtype)
        tail = torch.cat((h_ctx.to(g.dtype), ent), dim=-1)
        ordinary = self.ordinary_cat(torch.cat((u, tail), dim=-1)).float()
        push = self.base.sys1_cat_head(torch.cat((g, tail), dim=-1)).float() + rel
        use_push = self.choose_push(p_goal)
        return None, torch.where(use_push[:, None], push, ordinary)


def base_model(n_slots):
    return Grid9EntityFiberV2Cat(n_slots=n_slots).eval()


def build_models(control, base_ck, rel_ck):
    if len({int(x["seed"]) for x in (control, base_ck, rel_ck)}) != 1:
        raise ValueError("Seed mismatch")
    for name, t in base_ck["state"].items():
        if not name.startswith(HEADS) and not torch.equal(t, rel_ck["state"]["base." + name]):
            raise ValueError(f"Unshared frozen weight {name}")
    n = int(base_ck["n_slots"])
    if set(control["heads"]) != {k for k in base_ck["state"] if k.startswith(HEADS)}:
        raise ValueError("Incomplete control")
    ordinary = base_model(n)
    ordinary.load_state_dict(base_ck["state"] | control["heads"])
    rel = RelationalGrid9Policy(base_model(n))
    rel.load_state_dict(rel_ck["state"])
    beta, bias, stats = fit_gate(control["features"], control["event_target"], control["seed"])
    policy = RecoveredPolicy(copy.deepcopy(ordinary))
    # Retain just the ordinary action path before restoring the trained relational policy.
    extra = {k: v for k, v in policy.state_dict().items() if k.startswith("ordinary_")}
    policy.load_state_dict(rel_ck["state"] | extra | dict(beta=beta, intercept=bias))
    return ordinary.eval(), rel.eval(), policy.eval(), stats


def read_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def restore(path):
    ck = read_pt(path)
    model = RecoveredPolicy(base_model(ck["n_slots"]))
    model.load_state_dict(ck["state"])
    return model.eval()


def score_diff(a, b):
    return {
        key: sum(
            i != j for i, j in zip(v["per_task_solved"], b["levels"][key]["per_task_solved"], strict=True)
        )
        for key, v in a["levels"].items()
    }


def write_report(dest, report):
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(dest)


def run(a, s, device):
    start = time.monotonic()
    src = a.controls / f"control_s{s}.pt"
    while not src.exists() and time.monotonic() - start < a.wait:
        time.sleep(3)
    ref0 = json.loads((a.refs / "omni_v10" / f"v10_grid9_event_replay_ablation_s{s}.json").read_text())
    ref1 = json.loads((a.refs / "omni_v11" / f"v11_grid9_rel_dagger_s{s}.json").read_text())
    p0 = a.models / ref0["frozen_base_ckpt"]
    p1 = a.models / f"fiber_v11_grid9_rel_dagger_s{s}.pt"
    control = read_pt(src)
    if (
        sha(p0) != control["base_sha256"]
        or sha(p0) != ref0["base_sha256"]
        or sha(p1) != ref1["out_ckpt_sha256"]
    ):
        raise RuntimeError("Control and expert checkpoint receipts do not match")
    output = a.out / f"recovery_s{s}.json"
    ckpt = a.controls / f"recovered_s{s}.pt"
    meta = dict(seed=s, source=sha(Path(__file__)), base=sha(p0), ordinary=sha(src), relational=sha(p1))
    if output.exists():
        prev = json.loads(output.read_text())
        if prev["metadata"] != meta:
            raise ValueError(f"Refusing to mix results at {output}")
        if prev["complete"] and ckpt.is_file() and sha(ckpt) == prev["ckpt_sha256"]:
            return
    base = read_pt(p0)
    ordinary, rel, policy, stats = build_models(control, base, read_pt(p1))
    atomic_pt(ckpt, dict(seed=s, metadata=meta, n_slots=base["n_slots"], state=policy.state_dict()))
    print(f"s{s} train replay diagnostics", stats, flush=True)
    policy = restore(ckpt).to(device)
    ordinary, rel = ordinary.to(device), rel.to(device)
    report = dict(
        metadata=meta,
        complete=False,
        ckpt_sha256=sha(ckpt),
        control_train=control["train"],
        train_split_diagnostics=stats,
        results={},
        reproduction_mismatches={},
    )
    for panel, opts in PANELS.items():
        opts = dict(budget=25, **opts)
        v10 = eval_rel_policy_panel(OrdinaryPolicy(ordinary), a.clean, device, **opts)
        v11 = eval_rel_policy_panel(rel, a.clean, device, **opts)
        recovered = eval_rel_policy_panel(policy, a.clean, device, **opts)
        rates = {}
        for level in recovered["levels"]:
            from cleanjepa.worlds import Grid9PlanningWorld

            world = Grid9PlanningWorld(level, num_tasks=opts["num_tasks"], seed=opts["seed"])
            world.reset()
            rgb = world.goal_frames().permute(0, 2, 3, 1).contiguous().to(device)
            with (
                torch.inference_mode(),
                torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"),
            ):
                use = policy.choose_push(policy.base.encoder(rgb)).cpu()
            rates[level] = int(use.sum())
        report["results"][panel] = dict(v10=v10, v11=v11, recovered=recovered, push_selected=rates)
        mismatches = {}
        for name, arm, previous in (("v10", v10, ref0["arms"][ARM]), ("v11", v11, ref1["results"])):
            if panel in previous:
                mismatches[name] = score_diff(arm, previous[panel])
        report["reproduction_mismatches"][panel] = mismatches
        write_report(output, report)
        print(
            f"s{s} {panel} v10 / v11 / recovered (mean, L3)",
            [(x["mean_success_rate"], x["l3_success_rate"]) for x in (v10, v11, recovered)],
            "push choices",
            rates,
            "replication mismatches",
            mismatches,
            flush=True,
        )
    report["shared_latency"] = benchmark_rel_b1_latency(policy, device, warmups=100, iters=1000)
    report["complete"] = True
    write_report(output, report)
    print(f"s{s} shared latency", report["shared_latency"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--controls", type=Path, default=Path("models/multimodal/grid9_recovery"))
    p.add_argument("--models", type=Path, default=Path("models/multimodal"))
    p.add_argument("--refs", type=Path, default=Path("results/multimodal"))
    p.add_argument("--clean", type=Path, default=Path("/root/CleanJepa"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 42, 3072])
    p.add_argument("--wait", type=int, default=0)
    a = p.parse_args()
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.16, device.index)
    a.out.mkdir(exist_ok=True, parents=True)
    lock = (a.out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for s in a.seeds:
        run(a, s, device)
    print("Completed Grid9 recovery panels", flush=True)


if __name__ == "__main__":
    main()
