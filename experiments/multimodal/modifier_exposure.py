"""Explore the voice-dose confound after opening the original phrase results."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from fiberjepa.modifier import Readout, codes
from fiberjepa.steering import CHECKPOINT

from . import modifier_fit as reference
from . import modifier_lock, modifier_report
from .download import digest
from .modifier_phrases import phrases
from .robot_data import ensure

ROOT = Path("results/multimodal/modifier_exposure")
MODELS = Path("models/multimodal/modifier_exposure")
OUT = Path("benchmarks/multimodal/scores/modifiers/exposure.json")
ARMS = ("duplicate", "extra_voice", "add_writing")
CONTRASTS = (
    ("voice", "duplicate"),
    ("both", "duplicate"),
    ("add_writing", "extra_voice"),
    ("add_writing", "voice"),
)


def schedule(rng, n, voices, arm):
    idx, v = reference.schedule(rng, n, voices, "voice")
    a, b = v.chunk(2)
    if arm == "duplicate":
        return idx, torch.cat((b, b))
    if arm not in ("extra_voice", "add_writing"):
        raise ValueError("Unknown training comparison")
    extra = b if arm == "extra_voice" else torch.zeros_like(b)
    return torch.cat([idx, idx[: len(a)]]), torch.cat([a, b, extra])


def train(data, arm, seed):
    x, tok, y = data
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 490)
    head = Readout("patches")
    head.normalize((x if arm == "add_writing" else x[1:]).flatten(0, 1))
    opt = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.01)
    trace = []
    steps = reference.STEPS
    for i in range(steps):
        idx, v = schedule(rng, len(y), len(x) - 1, arm)
        logits, z = head(x[v, idx], tok[v, idx])
        loss = reference.objective(logits, z, y[idx], False)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        rate = 0.0001 + 0.00095 * (1 + math.cos(math.pi * i / (steps - 1)))
        opt.param_groups[0]["lr"] = rate
        opt.step()
        trace.append((float(loss.detach()), float(norm), rate))
    return head.eval(), np.asarray(trace)


def run_training():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train_data = reference.cached("balance")
    x, tok, y = reference.cached("test")
    for path in (ROOT, MODELS):
        path.mkdir(exist_ok=True, parents=True)
    for arm in ARMS:
        for seed in reference.SEEDS:
            head, trace = train(train_data, arm, seed)
            key = f"{arm}_{seed}"
            weights = MODELS / (key + ".pt")
            torch.save(
                dict(
                    variant="patches",
                    seed=seed,
                    arm=arm,
                    checkpoint=CHECKPOINT,
                    model=head.state_dict(),
                ),
                weights,
            )
            with torch.inference_mode():
                head = Readout.restore(weights, sha256=digest(weights))
                scores = torch.stack([head(a, b)[0] for a, b in zip(x, tok, strict=True)])
                pred = codes(scores.flatten(0, 1)).reshape(len(x), -1)
            np.savez_compressed(
                ROOT / (key + ".npz"),
                trace=trace,
                scores=scores.numpy(),
                weights=np.asarray(digest(weights), dtype="S64"),
                codes=pred.numpy(),
            )
            print(arm, seed, (pred == y).sum(1).tolist(), flush=True)


def predictions(arm, seed):
    if arm not in ARMS:
        return modifier_lock.read_predictions("test", reference.comparison(arm, seed))
    key = f"{arm}_{seed}"
    path = MODELS / (key + ".pt")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    ensure((weights["seed"], weights["arm"]) == (seed, arm), "Unknown weights")
    with np.load(ROOT / (key + ".npz"), allow_pickle=False) as f:
        Readout.restore(path, sha256=f["weights"].item().decode("ascii"))
        scores = f["scores"]
        ensure(
            f["trace"].shape == (reference.STEPS, 3)
            and np.isfinite(f["trace"]).all()
            and scores.shape == (5, len(phrases()["test"]), 6),
            "Invalid trace or test set",
        )
        pred = codes(torch.from_numpy(scores.reshape(-1, 6))).numpy().reshape(5, -1)
        ensure(np.array_equal(pred, f["codes"]), "Inconsistent decisions")
        return pred


def report(write=False):
    modifier_lock.run()
    y = np.asarray([v for _, v in phrases()["test"]])
    draw = modifier_report.strata(y, 123039)
    hits = {
        arm: np.stack([predictions(arm, s) == y for s in reference.SEEDS])
        for arm in ("both", "voice", *ARMS)
    }
    result = {}
    for name, selector in [("speech", slice(1, None)), ("writing", slice(None, 1))]:
        per = {arm: x[:, selector, :].mean(1) for arm, x in hits.items()}
        rates = {k: x.mean(-1).tolist() for k, x in per.items()}
        fields = {}
        for a, b in CONTRASTS:
            change = per[a] - per[b]
            fields[a + "_vs_" + b] = dict(
                by_seed=change.mean(-1).tolist(), **modifier_report.mean(change.mean(0), draw)
            )
        result[name] = dict(rates=rates, contrasts=fields)
    if write:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_text(json.dumps(result, indent=2) + "\n")
    ensure(json.loads(OUT.read_text()) == result, "Exposure results changed")
    print(result["speech"]["contrasts"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fit", action="store_true")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.fit:
        run_training()
    report(args.write)
