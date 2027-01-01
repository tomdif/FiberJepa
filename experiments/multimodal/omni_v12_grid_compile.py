"""Learn a compact action-conditioned dynamics model and compile reverse reachability.

This is a discrete, board-specific comparison. The image encoder quantizes mean
tile appearances using the replay dictionary. Moving codes are represented by
their coordinates. A neural predictor learns which of these codes translate
under a command. No ground-truth poses, colours, goal trajectories or rewards
are training inputs. The grid geometry and translation/reflection equivariance
are explicit priors. Offline value iteration turns predicted edges into an
all-goals direct policy. A separate feedforward student tests compression.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SIDE = 9
CELLS = SIDE**2
XY = np.indices((SIDE, SIDE)).reshape(2, -1).T.astype("int16")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(report, p):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(p)


def tile_means(rgb):
    x = np.asarray(rgb)
    if x.ndim != 4 or x.shape[1:] != (72, 72, 3) or x.dtype != np.uint8:
        raise ValueError(x.shape)
    return x.reshape(len(x), 9, 8, 9, 8, 3).mean((2, 4), dtype=np.float32).reshape(-1, CELLS, 3)


def dictionary(rgb):
    x = tile_means(rgb)
    codes, counts = np.unique(x.reshape(-1, 3), return_counts=True, axis=0)
    # Keep only persistent localized codes, ignoring the repeated field.
    codes = codes[counts == len(x)]
    if len(codes) != 2:
        raise ValueError("need two localized persistent patterns")
    return codes


def tokenize(rgb, codebook):
    x = tile_means(rgb)
    d = np.square(x[:, None] - codebook[None, :, None]).sum(3)
    loc = d.argmin(2)
    if (loc[:, 0] == loc[:, 1]).any() or (d.min(2) > 1.0e-4).any() or ((d < 1e-4).sum(2) != 1).any():
        raise ValueError("unrecognized input")
    return loc


def load_replay(p):
    import h5py

    with h5py.File(p, "r") as f:
        lengths = f["ep_len"][:]
        offsets = f["ep_offset"][:]
        assert len(lengths) == 1000 and (lengths == 60).all()
        perm = np.random.default_rng(0).permutation(len(lengths))
        # Only fit appearances on training frames.
        code = dictionary(f["pixels"][int(offsets[perm[100]]) : int(offsets[perm[100]]) + 16])
        loc = np.concatenate(
            [tokenize(f["pixels"][i : i + 1024], code) for i in range(0, len(f["pixels"]), 1024)]
        )
        u = f["action"][:].astype("float32")
    rows = lambda eps: (offsets[eps, None] + np.arange(59)).ravel()
    train = rows(perm[100:])
    val = rows(perm[:100])
    # Directly controlled code has more motion per issued command. The other
    # localized code is the target of the intervention, even if the goal RGB
    # also shows the agent in an incidental pose.
    order = np.argsort(-(loc[train + 1] != loc[train]).sum(0))
    loc = loc[:, order]
    code = code[order]
    actions = np.unique(u[train], axis=0)
    ident = (u[:, None, :] == actions[None, :, :]).all(2)
    if (ident.sum(1) != 1).any():
        raise ValueError("unseen action")
    act = ident.argmax(1)
    shifts = XY[loc[train + 1]] - XY[loc[train]]
    axes = []
    for i in range(len(actions)):
        moved = shifts[act[train] == i, 0]
        choices, cnt = np.unique(moved, return_counts=True, axis=0)
        axes.append(choices[cnt.argmax()])
    basis = np.array(axes)
    if not np.all(np.abs(basis).sum(-1) <= 1):
        raise ValueError("not single-axis data")
    info = dict(
        train_ids=sorted(perm[100:].tolist()),
        val_ids=sorted(perm[:100].tolist()),
        moved=(shifts != 0).any(-1).sum(0).tolist(),
        actions=actions.tolist(),
        observed_effect=basis.tolist(),
        dictionary=code.tolist(),
        training_rows=len(train),
    )
    return code, actions, basis, loc, act, train, val, info


def aligned(a, b):
    return (a * b).sum(-1)


def context(q, axes, interact=True):
    # Encode local relative offsets and proximity to both borders, in
    # coordinates aligned with the empirical action effect.
    side = axes[:, ::-1] * np.array([1, -1])
    delta = q[:, 1] - q[:, 0]
    forward = aligned(delta, axes)
    lateral = np.abs(aligned(delta, side))
    bounds = aligned(q - 4, axes[:, None])
    wall = (4 - bounds).clip(0, 2)
    codes = np.stack(
        (np.abs(axes).sum(1), wall[:, 0], wall[:, 1], forward.clip(-2, 2), lateral.clip(0, 2)), 1
    )
    if not interact:
        codes[:, 3:] = 0
    return codes.astype("float32")


def learn_edges(loc, actions, basis, train, val, interact):
    axes = basis[actions]
    q = XY[loc]
    x = context(q, axes, interact)
    shift = q[train + 1] - q[train]
    y = aligned(shift, axes[train, None])
    if not np.array_equal(shift, y[..., None] * axes[train, None]) or y.min() < 0 or y.max() > 1:
        raise ValueError("translation assumption violated")
    # Give each observed interaction context equal weight, including changes
    # that occur very rarely under the replay collection policy.
    patterns, ix = np.unique(x[train], axis=0, return_inverse=True)
    ix = ix.reshape(-1)
    prob = np.stack([np.bincount(ix, weights=c) / np.bincount(ix) for c in y.T], 1).astype("float32")
    net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))
    opt = torch.optim.AdamW(net.parameters(), lr=0.012)
    features = torch.from_numpy(patterns)
    target = torch.from_numpy(prob)
    for i in range(700):
        opt.zero_grad(set_to_none=True)
        logits = net(features)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        loss.backward()
        opt.step()

    def predict(q, axes):
        inp = torch.from_numpy(context(q, axes, interact))
        with torch.no_grad():
            return q + (net(inp) > 0).numpy()[..., None] * axes[:, None]

    info = dict(
        templates=len(patterns),
        ambiguous=int(((prob > 0) & (prob < 1)).any(1).sum()),
        loss=float(loss.detach()),
    )
    for k, idx in [("train", train), ("validation", val)]:
        pred = predict(q[idx], axes[idx])
        exact = (pred == q[idx + 1]).all((1, 2))
        rare = loc[idx, 1] != loc[idx + 1, 1]
        info[k] = dict(
            n=len(idx), correct=int(exact.sum()), rare=int(rare.sum()), rare_correct=int(exact[rare].sum())
        )
    return predict, net, info


def reverse_reach(predict, basis):
    # Enumerate all distinct placements of the two persistent visual codes.
    ids = np.arange(CELLS * CELLS)
    pair = np.stack([ids // CELLS, ids % CELLS], 1)
    allowed = pair[:, 0] != pair[:, 1]
    q = XY[pair]
    n = len(basis)
    after = predict(np.repeat(q, n, axis=0), np.tile(basis, (len(ids), 1))).reshape(len(ids), n, 2, 2)
    good = ((after >= 0) & (after < SIDE)).all((2, 3)) & (after[:, :, 0] != after[:, :, 1]).any(2)
    codes = after[..., 0].astype("int32") * SIDE + after[..., 1]
    edges = codes[..., 0] * CELLS + codes[..., 1]
    valid = good & allowed[:, None]
    edges = np.where(valid, edges, ids[:, None])
    # Columns are all possible goals for the indirectly controlled token.
    d = np.where((pair[:, 1, None] == np.arange(CELLS)) & allowed[:, None], 0, 100).astype("int16")
    for _ in range(40):
        dn = np.minimum(d, d[edges].min(1) + 1)
        if np.array_equal(d, dn):
            break
        d = dn
    cost = d[edges].transpose(0, 2, 1)
    opt = ((cost + 1) == d[..., None]) & (d[..., None] < 100)
    table = cost.argmin(2).astype(np.uint8)
    return (
        table,
        opt,
        d,
        dict(
            states=int(allowed.sum()),
            edges=int(valid.sum()),
            reachable=int((d < 100).sum()),
            depth=int(d[d < 100].max()),
        ),
    )


def inputs(pairs, goal):
    both = XY[pairs].astype("float32")
    a, b = both[:, 0], both[:, 1]
    g = XY[goal].astype("float32")
    x = b - a
    y = g - b
    # Include direction, separation, local proximity and border information.
    return np.concatenate(
        [
            v
            for d in (x, y)
            for v in (d / 8, np.sign(d), np.clip(d, -2, 2) / 2, np.abs(d), np.maximum(0, 2 - np.abs(d)))
        ]
        + [(b - 4) / 4, (g - 4) / 4],
        axis=1,
    )


def student(opt, dev, steps):
    ids, g = np.nonzero(opt.any(2))
    pair = np.stack([ids // CELLS, ids % CELLS], 1)
    x = torch.from_numpy(inputs(pair, g)).to(dev)
    labels = torch.from_numpy(opt[ids, g]).to(dev)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, labels.shape[1])
    ).to(dev)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0001)
    for s in range(steps):
        idx = torch.randint(len(x), (1024,), device=dev)
        z = net(x[idx])
        # Many shortest paths. Encourage probability on their union.
        objective = (z.logsumexp(-1) - z.masked_fill(~labels[idx], -1.0e6).logsumexp(-1)).mean()
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        sched.step()
    with torch.no_grad():
        pred = torch.cat([net(z).argmax(1) for z in x.split(8192)])
        ok = labels[torch.arange(len(x), device=dev), pred]
    return net.cpu().eval().requires_grad_(False), dict(
        pairs=len(x), optimal=int(ok.sum()), parameters=sum(p.numel() for p in net.parameters())
    )


class Direct:
    def __init__(self, code, actions, model, kind):
        self.code, self.actions, self.model, self.kind = code, actions, model, kind

    @torch.inference_mode()
    def __call__(self, rgb, goal):
        pair = tokenize(rgb, self.code)
        target = tokenize(goal, self.code)[:, 1]
        if self.kind == "student":
            index = self.model(torch.from_numpy(inputs(pair, target))).argmax(1).numpy()
        else:
            index = self.model[pair[:, 0] * CELLS + pair[:, 1], target]
        return self.actions[index]


def evaluate(actors, root, n, seed):
    sys.path.insert(0, str(root))
    from cleanjepa.worlds import Grid9PlanningWorld

    report = {}
    tag = None
    for key, actor in actors.items():
        w = Grid9PlanningWorld("l3", num_tasks=n, seed=seed)
        w.reset()
        image = lambda: w.render().permute(0, 2, 3, 1).contiguous().numpy()
        goal = w.goal_frames().permute(0, 2, 3, 1).contiguous().numpy()
        now = image()
        h = hashlib.sha256(now.tobytes() + goal.tobytes()).hexdigest()
        if tag is not None and tag != h:
            raise ValueError("Different panel")
        tag = h
        durations = []
        for i in range(330):
            j = i % n
            t = time.perf_counter_ns()
            actor(now[j : j + 1], goal[j : j + 1])
            if i >= 30:
                durations.append((time.perf_counter_ns() - t) / 1.0e6)
        solved = w.success().clone()
        if solved.any():
            raise ValueError("pre-solved")
        hits = torch.zeros(n, dtype=torch.int32)
        for t in range(25):
            active = ~solved
            if not active.any():
                break
            cmd = actor(now[active.numpy()], goal[active.numpy()])
            out = torch.zeros(n, 2)
            out[active] = torch.from_numpy(cmd)
            w.step(out, active=active)
            solved = w.success() | solved
            hits[solved & active] = t + 1
            now = image()
        report[key] = dict(
            seed=seed,
            n=n,
            wins=int(solved.sum()),
            hits=hits.tolist(),
            panel=tag,
            p50_ms=float(np.median(durations)),
            p95_ms=float(np.quantile(durations, 0.95)),
        )
        print(key, seed, n, int(solved.sum()), "p95", report[key]["p95_ms"], flush=True)
    return report


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.fit)
    np.random.seed(a.fit)
    if a.out.exists():
        raise ValueError("Run already exists")
    a.out.mkdir(parents=True)
    p = a.root / "data_grid9/grid9-l3-push/grid_l3.h5"
    code, actions, basis, loc, act, tr, val, info = load_replay(p)
    report = dict(fit=a.fit, data=sha(p), source=sha(Path(__file__)), info=info)
    actors = {}
    weights = dict(appearances=code, actions=actions)
    for key in ["independent", "coupled"]:
        f, model, diag = learn_edges(loc, act, basis, tr, val, key == "coupled")
        table, opt, d, stats = reverse_reach(f, basis)
        report[key] = dict(**diag, **stats)
        print(key, report[key], flush=True)
        actors[key] = Direct(code, actions, table, key)
        weights[key] = model.state_dict()
        weights[key + "_table"] = table
    net, stats = student(opt, a.device, a.steps)
    report["student"] = stats
    actors["student"] = Direct(code, actions, net, "student")
    weights["student"] = net.state_dict()
    file = a.out / "weights.pt"
    torch.save({k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in weights.items()}, file)
    report["weights"] = sha(file)
    save(report, a.out / "training.json")
    print("distilled", stats, flush=True)
    stats = evaluate(actors, a.root, a.count, a.panel)
    save(stats, a.out / "eval.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/root/CleanJepa"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fit", type=int, default=0)
    p.add_argument("--panel", type=int, default=81000)
    p.add_argument("--count", type=int, default=150)
    p.add_argument("--steps", type=int, default=3200)
    p.add_argument("--device", default="cpu")
    run(p.parse_args())
