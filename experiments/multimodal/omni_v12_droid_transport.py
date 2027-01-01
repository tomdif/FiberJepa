"""Predict projected image motion in a camera-specific frame.

A command is expressed as a regularized combination of four old commands.
Apply the same coefficients to the corresponding past visual motions. A small
predictor combines those projected motions with the command and previous flow,
then matches a visual target in a learned embedding. The predictor never sees
the current target. At retrieval time the evaluator compares each of six
predictions to the observed target, after shuffling the candidate order.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .omni_v12_cache import file_digest, save_json
from .omni_v12_droid_motion import BLOCK, HOLDOUT

GAP = 16
NREF = 4
K = 6


def flow_summary(a):
    # Time-odd translation, circulation and expansion, plus speed and extent.
    # All fields come from displacements measured between the two images.
    a = a.reshape(-1, 196, 6)
    y, x = torch.meshgrid(torch.linspace(-1, 1, 14), torch.linspace(-1, 1, 14), indexing="ij")
    coords = torch.stack([x, y], -1).reshape(1, 196, 2)
    mag = a[..., 4:5]
    energy = a[..., 5:6]
    outputs = []
    for weights in (mag, energy):
        p = weights / (weights.sum(1, keepdim=True) + 1e-4)
        xy = coords - (p * coords).sum(1, keepdim=True)
        v = a[..., :2] if weights is mag else a[..., 2:4] / mag.clamp_min(1e-4)
        u = (p * v).sum(1)
        omega = (xy[..., 0] * v[..., 1] - xy[..., 1] * v[..., 0])[..., None]
        div = (xy * v).sum(2, keepdim=True)
        outputs.extend(
            [u, (p * omega).sum(1), (p * div).sum(1), (p * mag).sum(1), (p * v.square()).sum(1).sqrt()]
        )
    outputs.extend([energy.mean(1).sqrt(), mag.mean(1)])
    x = torch.cat(outputs, 1)
    return x.asinh()


def load(root):
    digests = json.loads((root / "complete.json").read_text())
    if any(file_digest(root / k) != v for k, v in digests.items()):
        raise ValueError("Corrupted cache")
    index = json.loads((root / "meta.json").read_text())
    if index["groups"] != file_digest(HOLDOUT) or index["stride"] != 2 or index["block"] != 4:
        raise ValueError("Wrong sampling")
    offsets = np.r_[0, np.cumsum(index["sizes"])]
    intervals = {
        k: (int(lo), int(hi)) for k, lo, hi in zip(index["ids"], offsets[:-1], offsets[1:], strict=True)
    }
    commands = np.load(root / "commands.npy", allow_pickle=False)
    views = []
    for c in (1, 2):
        with np.load(root / f"cam{c}.npz", allow_pickle=False) as f:
            flows = torch.from_numpy(f["flow"])
            views.append(torch.cat([flow_summary(batch.float()) for batch in flows.split(768)]))
    return intervals, commands, torch.stack(views), digests


def controls(actions, scale):
    # Normalize per frame, then average, matching the old four-step blocks.
    cmd = torch.tensor((actions / scale).clip(-1, 1), dtype=torch.float32)
    block = cmd.unfold(0, BLOCK, 1).transpose(1, 2)
    means = block.mean(1)
    diff = block[:, 2:].mean(1) - block[:, :2].mean(1)
    return torch.cat(
        [means, diff, means[:, :3].norm(dim=-1, keepdim=True), means[:, 3:6].norm(dim=-1, keepdim=True)], -1
    )


def references(actions, t):
    hi = t - GAP - BLOCK
    if hi < 0:
        raise ValueError("Insufficient causal context")
    idx = np.arange(0, hi + 1, 2)
    xyz = actions[idx, :3].astype(np.float64)
    mag = np.linalg.norm(xyz, axis=-1)
    unit = xyz / np.maximum(mag[:, None], 1e-8)
    selected = []
    score = mag + 1e-4
    for _ in range(NREF):
        values = score.copy()
        if selected:
            values *= 1 - 0.85 * np.abs(unit @ unit[selected].T).max(1)
            if len(set(selected)) < len(idx):
                values[selected] = -1
        selected.append(int(np.argmax(values)))
    return idx[selected]


def rows(intervals, ids, cmd):
    data = []
    arr = cmd.numpy()
    for ep in ids:
        lo, hi = intervals[ep]
        for t in range(GAP + BLOCK, hi - lo - 2 * BLOCK):
            data.append([lo + t, *list(lo + references(arr[lo:hi], t))])
    return np.asarray(data, dtype=np.int64)


def panels(intervals, ids, cmd, seed=1279, count=60):
    arr = cmd.numpy()
    rng = np.random.default_rng(seed)
    panels = []
    for _ in range(count):
        chunk = []
        for ep in rng.choice(ids, K, replace=False).tolist():
            lo, hi = intervals[ep]
            t = int(rng.integers(GAP + BLOCK, hi - lo - 2 * BLOCK))
            chunk.append([int(ep), t, *references(arr[lo:hi], t).tolist()])
        panels.append(
            dict(
                episode_ids=[x[0] for x in chunk],
                frame_indices=[x[1] for x in chunk],
                ref_frame_indices=[x[2:] for x in chunk],
                presentation_perms=[rng.permutation(K).tolist() for _ in chunk],
            )
        )
    return panels


def project(cmd, old_cmd, old_v, ridge=0.16):
    # Each row of a batch gets its own motion basis. Residual command components
    # outside that span are left for the global model. Never invert a 3x1 motion.
    k = old_cmd[..., :3]
    mat = k.transpose(1, 2) @ k + ridge * torch.eye(3, dtype=k.dtype, device=k.device)
    trans = torch.linalg.solve(mat, k.transpose(1, 2))
    w = cmd[..., :3] @ trans
    tail = cmd[..., :3] - w @ k
    return w @ old_v, tail, w.norm(dim=-1, keepdim=True)


def mlp(din, dout, width=96):
    return nn.Sequential(
        nn.Linear(din, width),
        nn.LayerNorm(width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, dout),
    )


class MotionJEPA(nn.Module):
    def __init__(self, context):
        super().__init__()
        self.context = context
        self.encoder = mlp(16, 32)
        self.predictor = mlp(16 + 16 + 16 + 4, 32)

    def predict(self, candidates, previous, ref_cmd, ref_visual):
        motion, residual, confidence = project(candidates, ref_cmd, ref_visual)
        history = previous[:, None].expand_as(motion)
        cal = torch.cat([motion, residual, confidence], -1)
        if not self.context:
            cal = torch.zeros_like(cal)
        x = torch.cat([candidates, history, cal], -1)
        return F.normalize(self.predictor(x), dim=-1)

    def embed(self, observed):
        return F.normalize(self.encoder(observed), dim=-1)


def mirror_masks(flags):
    """A horizontal reflection reverses x motion and the sign of circulation."""
    signs = torch.ones((len(flags), 16), device=flags.device)
    signs[:, [0, 2, 7, 9]] = torch.where(flags[:, None], -1.0, 1.0)
    return signs


def fit(model, bank, u, v, count, seed, variant="pairs"):
    rng = np.random.default_rng(seed)
    distractors = np.random.default_rng(seed + 3331)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, count, eta_min=0.00008)
    batch = 128
    for i in range(count):
        x = bank[rng.integers(0, len(bank), batch)]
        idx, refs = x[:, 0], x[:, 1:]
        cam = rng.integers(0, 2, batch)
        current = v[cam, idx]
        prev = v[cam, idx - BLOCK]
        old = v[cam[:, None], refs]
        if variant == "reflected":
            signs = mirror_masks(torch.from_numpy(distractors.random(batch) < 0.5))
            current, prev, old = current * signs, prev * signs, old * signs[:, None]
        target = model.embed(current)
        candidates = u[idx, None]
        if variant != "pairs":
            shifts = distractors.choice(np.arange(1, batch), size=5, replace=False)
            neg = torch.stack([candidates[:, 0].roll(int(k), 0) for k in shifts], dim=1)
            if variant == "reversal":
                reverse = candidates.clone()
                reverse[:, :, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]] *= -1
                neg = torch.cat([neg, reverse], dim=1)
            candidates = torch.cat([candidates, neg], dim=1)
        hypotheses = model.predict(candidates, prev, u[refs], old)
        pred = hypotheses[:, 0]
        logits = pred @ target.T / 0.075
        ids = torch.arange(len(x))
        loss = 0.5 * (F.cross_entropy(logits, ids) + F.cross_entropy(logits.T, ids))
        if variant != "pairs":
            score = (hypotheses * target[:, None]).sum(-1) / 0.075
            conditional = F.cross_entropy(score, torch.zeros(len(x), dtype=torch.long))
            loss = conditional + 0.3 * loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if (i + 1) % 500 == 0:
            print("fit", seed, model.context, i + 1, round(float(loss.detach()), 4), flush=True)
    return model.eval()


def prepare_panel(intervals, groups, allowed):
    output = []
    for g in groups:
        if len(set(g["episode_ids"])) != K or not set(g["episode_ids"]) <= set(allowed):
            raise ValueError("Wrong split")
        for eid, t, refs, perm in zip(
            g["episode_ids"], g["frame_indices"], g["ref_frame_indices"], g["presentation_perms"], strict=True
        ):
            lo, hi = intervals[eid]
            if (
                t + BLOCK >= hi - lo
                or len(refs) != NREF
                or sorted(perm) != list(range(K))
                or min(refs) < 0
                or max(refs) + BLOCK > t - GAP
            ):
                raise ValueError("Invalid boundary or future calibration")
            output.append([lo + t, *[lo + x for x in refs], *perm])
    x = torch.tensor(output)
    return x[:, 0], x[:, 1 : 1 + NREF], x[:, 1 + NREF :]


@torch.inference_mode()
def evaluate(model, intervals, groups, allowed, u, v, cam, condition):
    idx, refs, perm = prepare_panel(intervals, groups, allowed)
    n = len(idx)
    other = torch.arange(n).reshape(-1, K).roll(-1, 1).flatten()
    blocks = idx.reshape(-1, K).repeat_interleave(K, 0).gather(1, perm)
    candidate = u[blocks]
    true = (blocks == idx[:, None]).long().argmax(1)
    target = model.embed(v[cam, idx])
    old_vis = v[cam, refs[other] if condition == "shuffled" else refs]
    prev = v[cam, idx - BLOCK]
    if condition == "blind":
        prev = torch.zeros_like(prev)
        old_vis = torch.zeros_like(old_vis)
        target = model.embed(torch.zeros_like(v[cam, idx]))
    if condition == "no_future":
        target = model.embed(prev)
    if condition == "other_target":
        target = target[other]
    pred = model.predict(candidate, prev, u[refs], old_vis)
    scores = (pred * target[:, None]).sum(-1)
    if not scores.isfinite().all():
        raise RuntimeError("Nonfinite score")
    choice = scores.argmax(1)
    hit = choice == true
    true_score = scores.gather(1, true[:, None])
    rank = 1 + (scores > true_score).sum(-1)
    return dict(
        n=n,
        wins=int(hit.sum()),
        top1=round(100 * float(hit.double().mean()), 3),
        mean_rank=round(float(rank.float().mean()), 3),
        rank=rank.tolist(),
        choice=choice.tolist(),
        true=true.tolist(),
    )


def run(a):
    torch.set_num_threads(2)
    dev, raw, vis, hashes = load(a.cache / "development")
    final = a.protocol == "fixed"
    train = list(range(68 if final else 52))
    ds = np.concatenate([np.arange(*dev[i]) for i in train])
    scale = np.maximum(np.percentile(np.abs(raw[ds]), 98, 0), 1e-4).astype("float32")
    u = controls(raw, scale)
    bank = rows(dev, train, u)
    if final:
        intervals, raw_eval, v_eval, eval_hashes = load(a.cache / "test")
        record = json.loads(HOLDOUT.read_text())
        groups = record["saved_symmetric_groups"]
        test = record["heldout_episode_ids"]
        tests = {k: groups[k + "_groups"] for k in ("all_windows", "active_motion")}
        u_eval = controls(raw_eval, scale)
    else:
        intervals, u_eval, v_eval, eval_hashes = dev, u, vis, hashes
        test = [k for k in range(52, 68) if intervals[k][1] - intervals[k][0] > GAP + 3 * BLOCK]
        tests = {"dev": panels(intervals, test, u)}
    if set(train) & set(test):
        raise RuntimeError("Split overlap")
    a.out.mkdir(parents=True, exist_ok=True)
    proto = dict(
        source=file_digest(Path(__file__)),
        protocol=a.protocol,
        variant=a.variant,
        seed=a.seed,
        steps=a.steps,
        train=train,
        evaluation=test,
        excluded_short_dev=[] if final else sorted(set(range(52, 68)) - set(test)),
        training_hash=hashes,
        evaluation_hash=eval_hashes,
        scale=scale.tolist(),
        panels=tests,
    )
    if (a.out / "plan.json").exists() and json.loads((a.out / "plan.json").read_text()) != proto:
        raise RuntimeError("Different plan")
    save_json(a.out / "plan.json", proto)
    result = {}
    for context in (False, True):
        torch.manual_seed(a.seed)
        model = fit(MotionJEPA(context), bank, u, vis, a.steps, a.seed, a.variant)
        label = "transport" if context else "static"
        weights = a.out / (label + ".pt")
        torch.save(model.state_dict(), weights)
        result[label] = {"sha256": file_digest(weights)}
        for name, group in tests.items():
            panel_result = {}
            for cam in range(2):
                values = {}
                for condition in (
                    ["normal", "shuffled", "blind", "no_future", "other_target"]
                    if context
                    else ["normal", "no_future", "other_target"]
                ):
                    scores = evaluate(model, intervals, group, test, u_eval, v_eval, cam, condition)
                    values[condition] = scores
                panel_result[str(cam + 1)] = values
                print(label, name, cam + 1, {k: v["top1"] for k, v in values.items()}, flush=True)
            result[label][name] = panel_result
        save_json(a.out / "result.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("scratch/v12_droid"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--protocol", choices=["dev", "fixed"], default="dev")
    p.add_argument("--variant", choices=["pairs", "conditional", "reflected", "reversal"], default="pairs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1800)
    run(p.parse_args())
