"""Fit, register and predict in three distinct steps. No confirmation labels here."""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from experiments.transfer.records import read, require, sha, write

from .fit import BATCH, STEPS, Selector, material, train
from .signals import VIEWS, commands, inputs, profile
from .source import (
    CODE,
    DATA,
    HOME,
    MODEL,
    PUBLIC,
    SOURCE,
    baseline,
    dataset,
    digest,
    fitting,
    load,
)

HERE = Path("experiments/decision")
DOC = Path("benchmarks/decision")
LOCK = DOC / "registration.json"
CV = DOC / "development.json"
RUN = Path("results/decision")
BASIS = (11817, 42, 3072)
PRIMARY = (("terminal_region", "d_jepa"), ("terminal_region", "terminal_direct"))
SECONDARY = (
    ("terminal_region", "base"),
    ("terminal_region", "median"),
    ("terminal_region", "bare_direct"),
    ("trajectory_region", "terminal_region"),
    ("full_region", "d_jepa"),
    ("full_region", "bare_direct"),
    ("full_region", "full_direct"),
    ("full_direct", "bare_direct"),
    ("full_direct", "d_jepa"),
    ("d_jepa", "base"),
    ("d_jepa", "median"),
    ("bare_direct", "median"),
)
BOOT = 85977403
DRAWS = 100000
FAMILY = 1.0 - 0.05 / len(PRIMARY)
FIXED = ("lewm", "tdjepa", "base", "d_jepa", "median", "neighbors")
TASKS = tuple(
    (v, m) for v in VIEWS for m in ("direct", "region") if not (v == "bare" and m == "region")
)
NAMES = tuple(v + "_" + m for v, m in TASKS)
TAGS = FIXED + NAMES


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def restrict(values, view):
    allowed = []
    if view != "bare":
        allowed.append("features")
    if view in ("trajectory", "full"):
        allowed.extend(["lewm_future", "tdjepa_future", "lewm_goal", "tdjepa_goal"])
    if view in ("full", "commands", "bare"):
        allowed.append("candidate_actions")
    return {k: values[k] for k in allowed}


def design():
    py = [HERE / f"{k}.py" for k in ("source", "fit", "signals", "study", "analysis")]
    docs = [DOC / "protocol.md", CV]
    return dict(
        releases=PUBLIC,
        modules=SOURCE,
        code=CODE,
        data=DATA,
        model=MODEL,
        inputs={str(p): sha(p) for p in (*py, *docs)},
        seeds=list(BASIS),
        steps=STEPS,
        batch=BATCH,
        primary=list(map(list, PRIMARY)),
        secondary=list(map(list, SECONDARY)),
        fields=list(TAGS),
        draws=DRAWS,
        seed=BOOT,
        level=FAMILY,
    )


def weights(net):
    h = hashlib.sha256()
    for name, v in net.state_dict().items():
        h.update(name.encode())
        h.update(v.detach().numpy().astype("<f4", copy=False).tobytes())
    return h.hexdigest()


def restore(path, receipt, seed, tag):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    model = Selector(saved["size"])
    model.load_state_dict(saved["net"])
    require(
        weights(model) == receipt and saved["seed"] == seed and saved["tag"] == tag,
        "Checkpoint mismatch",
    )
    return model.eval()


def build(root, folder):
    with dataset(root) as a:
        x, y, cal = fitting(a)
    x = material({k: q[~cal] for k, q in x.items()})
    y = torch.from_numpy(y[~cal]).float()
    features = {v: inputs(restrict(x, v), v) for v in VIEWS}
    h = profile({"features": x["features"]}, y)
    report = {}
    for seed in BASIS:
        out = folder / f"fit_{seed}"
        out.mkdir(parents=True, exist_ok=True)
        report[str(seed)] = {}
        for view, mode in TASKS:
            tag = view + "_" + mode
            file = out / (tag + ".pt")
            require(not file.exists(), "Fit in a new folder")
            t = features[view]
            model, history = train(t, y, h if view != "bare" else torch.zeros_like(h), seed, mode)
            rec = weights(model)
            report[str(seed)][tag] = rec
            torch.save(
                dict(size=t.shape[-1], tag=tag, seed=seed, net=model.state_dict(), curve=history),
                file,
            )
            restore(file, rec, seed, tag)
        print("Verified fits", seed, len(TASKS), flush=True)
    return report


def verify(folder, weights_too=False):
    register = read(LOCK)
    require(design() == register["design"], "Source lock")
    if weights_too:
        for seed in BASIS:
            for tag in NAMES:
                restore(
                    folder / f"fit_{seed}" / (tag + ".pt"),
                    register["weights"][str(seed)][tag],
                    seed,
                    tag,
                )
    return register


def pick(score):
    """The learned selector gets no ID. Reject ambiguous ties at the maximum."""
    require(torch.isfinite(score).all(), "Scores")
    keep = score.amax(1, keepdim=True) == score
    require((keep.sum(1) == 1).all(), "Tied predictions at full precision")
    return score.argmax(-1).numpy()


def controls(root, x):
    choices = {name: x[name + "_cost"].argmin(1) for name in ("lewm", "tdjepa")}
    choices["base"] = x["base_scores"].argmin(1)
    choices["d_jepa"] = baseline(root, x)
    u = torch.as_tensor(x["candidate_actions"], dtype=torch.float32)
    choices["median"] = commands(u)[-1].argmin(-1).numpy()
    # Include the point itself in the 32 distances.
    r = torch.cdist(u.flatten(2), u.flatten(2))
    choices["neighbors"] = r.topk(32, largest=False).values.mean(-1).argmin(-1).numpy()
    return choices


@torch.no_grad()
def select(root, folder, registration, x):
    controls_only = controls(root, x)
    t = material(x)
    perm = torch.as_tensor(np.random.default_rng(704).permutation(63))
    ordinary = {v: inputs(restrict(t, v), v) for v in VIEWS}
    switched = {k: (q if k.endswith("_goal") else q[:, perm]) for k, q in t.items()}
    probe = {v: inputs(restrict(switched, v), v) for v in VIEWS}
    checks = {}
    results = {}
    for seed in BASIS:
        scores = dict(controls_only)
        checks[str(seed)] = {}
        for view, mode in TASKS:
            tag = view + "_" + mode
            m = restore(
                folder / f"fit_{seed}" / (tag + ".pt"),
                registration["weights"][str(seed)][tag],
                seed,
                tag,
            )
            logits = m(ordinary[view])[0]
            scores[tag] = pick(logits)
            other = m(probe[view])[0]
            changes = int((perm.numpy()[pick(other)] != scores[tag]).sum())
            checks[str(seed)][tag] = dict(
                order_changes=changes,
                max_logit_difference=float((logits[:, perm] - other).abs().max()),
            )
        require(tuple(scores) == TAGS, "Missing decision")
        # Save the literal IDs only after choosing an index. Never equate a
        # position in an array with the identifier assigned by the benchmark.
        results[str(seed)] = np.column_stack(
            [x["candidate_ids"][np.arange(len(a)), a] for a in scores.values()]
        ).astype("<i8")
    return results, checks


def predict(root, folder, calibrate):
    lock = verify(folder, True)
    with dataset(root) as a:
        raw = load(a, "train")
        if calibrate:
            _, _, mask = fitting(a)
            x = {k: q[mask] for k, q in raw.items()}
            group = "calibration"
        else:
            # No label file is opened in this branch.
            x = load(a, "independent_256")
            group = "confirmation"
    require(not (folder / (group + ".npz")).exists(), "Existing predictions")
    predictions, checks = select(root, folder, lock, x)
    predictions["sources"] = x["episode_ids"].astype("<i8")
    predictions["starts"] = x["start_ids"].astype("<i8")
    proof = {k: digest(v) for k, v in predictions.items()}
    key = folder / (group + ".json")
    np.savez_compressed(folder / (group + ".npz"), **predictions)
    report = dict(registration=sha(LOCK), selected=proof, order=checks)
    write(key, report)
    print(group, "decisions", len(predictions["starts"]), proof[str(BASIS[0])], flush=True)


def main():
    c = argparse.ArgumentParser()
    c.add_argument("action", choices=["fit", "register", "verify", "selection", "calibration"])
    c.add_argument("--root", type=Path, default=HOME)
    c.add_argument("--folder", type=Path, default=RUN)
    args = c.parse_args()
    setup()
    dest = args.folder
    if args.action == "fit":
        result = build(args.root, dest)
        write(dest / "fits.json", result)
        print("Fit hashes", sha(dest / "fits.json"))
    elif args.action == "register":
        require(not LOCK.exists() and not (dest / "confirmation.npz").exists(), "Already started")
        result = read(dest / "fits.json")
        for seed in BASIS:
            for tag in NAMES:
                restore(dest / f"fit_{seed}" / (tag + ".pt"), result[str(seed)][tag], seed, tag)
        write(
            LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), design=design(), weights=result)
        )
        print("Registration", sha(LOCK))
    elif args.action == "verify":
        verify(dest)
        print("Registration", sha(LOCK))
    else:
        predict(args.root, dest, args.action == "calibration")


if __name__ == "__main__":
    main()
