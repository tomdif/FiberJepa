"""Joint latent motion training. Fit the same transition adapter to all cameras and interfaces.

The pooled predictor consumes an action Gram matrix and four earlier effects.
Evaluation never refits. No outcome labels or scene identifiers are inputs.
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_motion_head as h
from .omni_v12_cache import file_digest, save_json

OUT = Path("results/multimodal/omni_v12/comparison")
TRAIN = OUT / "pooled"
ROOT = OUT / "latent_head"
SEEDS = [42, 3072, 3073]
STEPS = 1600
BATCH = 160
MODEL = "0bfdcf569d89c9db2d4867c0314bf6554804f00cf95dce9cd3c61b49465dcf96"
FEATURES = ["flux", "local", "speed"]


def read(path):
    return json.loads(path.read_text())


def pack(action, features):
    x = F.pad(torch.tensor(action, dtype=torch.float32), (0, 8 - len(action[0][0]))).clamp(-1.0, 1.0)
    y = torch.cat([torch.as_tensor(features[k], dtype=torch.float32) for k in FEATURES], 1)
    assert x.shape == (10, 4, 8) and y.shape == (10, 19) and y.isfinite().all() and x.isfinite().all()
    return x, y


def batches(items):
    return tuple(torch.stack(y) for y in zip(*items, strict=True))


def training():
    source = read(TRAIN / "plan.json")
    assert source["model"] == MODEL
    sets = []
    records = []
    for t in source["domains"]:
        path = TRAIN / (t + ".json")
        x = read(path)
        assert x["plan"] == file_digest(TRAIN / "plan.json")
        # Both views supply equal weight within a single real-source group.
        rows = x["rows"]
        samples = [pack(row["actions"], row["features"]) for row in rows]
        if t.startswith("droid"):
            assert max(v["episode"] for v in rows) < 68
        if t == "droid2":
            sets[-1].extend(samples)
        else:
            sets.append(samples)
        records.append(dict(file=t, count=len(samples), sha=file_digest(path)))
    assert len(sets) == 5 and BATCH % len(sets) == 0
    return [batches(x) for x in sets], records


def fit(data, seed, steps=STEPS, device="cuda"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Each of the five training sources contributes equally to scaling and batches.
    mean = torch.stack([y.mean((0, 1)) for x, y in data]).mean(0)
    spread = torch.stack([(y - mean).square().mean((0, 1)) for x, y in data]).mean(0).sqrt()
    model = h.Response(mean, spread).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
    data = [(x.to(device), y.to(device)) for x, y in data]
    trace = []
    g = torch.Generator(device=device).manual_seed(seed + 1841)
    for step in range(steps):
        parts = []
        for x, y in data:
            idx = torch.randint(len(x), (BATCH // len(data),), generator=g, device=device)
            parts.append((x[idx], y[idx]))
        x, y = [torch.cat(z) for z in zip(*parts, strict=True)]
        score = model.cost(x[:, :4], y[:, :4], x[:, 4:], y[:, 4:])
        loss = h.objective(score)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        if step % 200 == 0 or step == steps - 1:
            trace.append([step + 1, float(loss.detach())])
            assert np.isfinite(trace[-1][1])
    return model.cpu().eval().requires_grad_(False), trace


def logs():
    # These records are opened only after fitting.
    data = {}
    for t in read(TRAIN / "plan.json")["domains"]:
        rows = []
        for src in sorted((OUT / "motion_check" / t).glob("case_*.json")):
            item = read(src)
            if t.startswith("droid") and item["episode"] < 68:
                continue
            feat = OUT / "relative" / t / src.name
            pair = read(feat)
            assert pair["record"] == file_digest(src)
            rows.append((item, pair["features"], item["selection"], file_digest(src), file_digest(feat)))
        data[t] = rows
    extra = []
    for row in read(TRAIN / "external.json")["rows"]:
        file = OUT / f"motion_match/droid/case_{row['i']:03}.json"
        rel = OUT / f"reliability/droid/case_{row['i']:03}.json"
        r = read(rel)
        assert file_digest(file) == r["original"]
        obs = np.diag(r["distances"])
        copy = np.array(r["copy"])
        chosen = "flux" if (obs > copy).sum() >= 3 and obs.sum() > 2 * copy.sum() else "world"
        old = read(file)
        assert row["actions"] == old["actions"] and row["images"] == old["images"]
        extra.append((old, row["features"], chosen, file_digest(file), file_digest(rel)))
    data["external"] = extra
    return data


@torch.inference_mode()
def evaluate(model, samples):
    x, y = batches([pack(v["actions"], feat) for v, feat, *_ in samples])
    c = x[:, :4]
    obs = y[:, :4]
    q = x[:, 4:]
    target = y[:, 4:]
    perm = torch.tensor([v["order"] for v, *_ in samples])

    # Predictions and scoring are per query. Reordering afterward is safe
    # because the model never compares candidates internally.
    def scores(ref, cmd, act):
        return model.cost(ref, cmd, act, target).gather(2, perm)

    matrix = dict(
        learned=scores(c, obs, q),
        shifted=scores(c, obs.roll(1, 1), q),
        blind=scores(c, model.center.expand_as(obs), q),
        negative=scores(c, obs, -q),
    )
    assert all(v.isfinite().all() for v in matrix.values())
    return [
        dict(
            i=v["i"],
            record=src,
            features=feat,
            selection=pick,
            values={k: m[j].tolist() for k, m in matrix.items()},
        )
        for j, (v, _, pick, src, feat) in enumerate(samples)
    ]


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.12)
    data, records = training()
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        head=file_digest(Path(h.__file__)),
        model=MODEL,
        source=file_digest(TRAIN / "plan.json"),
        features=FEATURES,
        inputs=records,
        seeds=SEEDS,
        batch=BATCH,
        steps=STEPS,
        criterion="One head per fit spanning all five training sources. Calibrate from four earlier action-effect pairs with no gradient update. Primary uses this shared head only where the stricter error check rejects the original forecast. Compare direct, stand-alone, shifted, blind and negated command scores on the same retrieval examples for every domain. Report per-fit changes, repeated panel status, all losses. No result statements before each fit is complete. No policy changes.",
    )
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    for seed in SEEDS:
        out = ROOT / f"seed_{seed}.json"
        ck = ROOT / f"seed_{seed}.pt"
        if out.exists():
            assert read(out)["plan"] == lock and read(out)["sha"] == file_digest(ck)
            continue
        assert not ck.exists()
        tic = time.monotonic()
        model, trace = fit(data, seed)
        seconds = time.monotonic() - tic
        state = model.state_dict()
        torch.save(dict(state=state, plan=lock, seed=seed), ck)
        reports = {k: evaluate(model, v) for k, v in logs().items()}
        save_json(
            out,
            dict(
                plan=lock,
                seed=seed,
                sha=file_digest(ck),
                params=sum(p.numel() for p in model.parameters()),
                seconds=seconds,
                trace=trace,
                results=reports,
            ),
        )
        print("fit", seed, round(seconds, 1), trace[-1], flush=True)


if __name__ == "__main__":
    run()
