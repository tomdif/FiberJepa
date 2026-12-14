"""Paired multimodal measurements. Cluster on the experimental unit, never a sensor tick."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import audit, inertial_eval
from .download import digest
from .robot_data import ensure


def exact(a, b, keys=("row", "cluster")):
    for k in keys:
        ensure(np.array_equal(a[k], b[k]), "Unmatched observations " + k)


def compare(first, second, cluster=None, *, scale=1, equal=False, seed=182904, draws=20000):
    """Resample whole clusters. Use a ratio for unequal sizes, or equal cluster weighting."""
    x, y = (np.asarray(z, np.float64) for z in (first, second))
    ensure(x.shape == y.shape and x.ndim == 1 and len(x), "Pair shape")
    ensure(np.isfinite(x).all() and np.isfinite(y).all(), "Nonfinite comparison")
    if cluster is None:
        cluster = np.arange(len(x))
    ensure(np.asarray(cluster).shape == x.shape, "Unit shape")
    _, group = np.unique(cluster, return_inverse=True)
    count = np.bincount(group)
    delta = np.bincount(group, weights=(x - y) * scale)
    if equal:
        delta /= count
        count = np.ones_like(count)
    rng = np.random.default_rng(seed)
    results = []
    step = max(1, 200000 // len(count))
    for start in range(0, draws, step):
        j = rng.integers(len(count), size=(min(step, draws - start), len(count)))
        results.append(delta[j].sum(1) / count[j].sum(1))
    lower, upper = np.quantile(np.concatenate(results), (0.025, 0.975))
    return dict(
        n=len(x),
        units=len(count),
        equal=equal,
        difference=float(delta.sum() / count.sum()),
        ci95=[float(lower), float(upper)],
        higher=int((delta > 0).sum()),
        lower=int((delta < 0).sum()),
        ties=int((delta == 0).sum()),
    )


def compare_voice(d, other, mode="voice"):
    exact(d, other, ("utterance", "speaker", "label", "cross"))
    a, b = d["voice"], other[mode]
    cross = d["cross"].astype(bool)
    ensure(a.ndim == 3 and a.shape[1:] == (2, 2) and cross.shape == a[:, 0].shape, "Group layout")
    ensure(np.all(cross.sum(1) == 1), "One crossing cue")

    def paired(q):
        return q[np.arange(len(q)), :, cross.argmax(1)].all(-1)

    return {
        "four_decisions_pp": compare(a.mean((1, 2)), b.mean((1, 2)), scale=100),
        "by_speaker_pp": compare(
            a.mean(1).ravel(), b.mean(1).ravel(), d["speaker"].ravel(), scale=100
        ),
        "both_crossings_pp": compare(paired(a), paired(b), scale=100),
        "perfect_group_pp": compare(a.all((1, 2)), b.all((1, 2)), scale=100),
    }


def order(data, variant="all"):
    ep = data["cluster"].reshape(-1, 2)
    ensure(
        (ep[:, 0] == ep[:, 1]).all() and len(np.unique(ep)) == len(ep), "Matched intervention pairs"
    )

    def gaps(k):
        return np.diff(data[k].astype(float).reshape(-1, 2), axis=1).ravel()

    product = gaps("cart_truth") * gaps(variant + "_position")
    return (product > 0).astype(float) + 0.5 * (product == 0)


def dynamics(a, b):
    exact(a, b, ("row", "cluster", "cart_truth"))
    return {
        "order_pp": compare(order(a), order(b), scale=100),
        "mean_only_pp": compare(order(a), order(a, "net"), scale=100),
        "no_force_pp": compare(order(a), order(a, "blindforce"), scale=100),
        "trained_mean_tied": int((np.diff(b["all_position"].reshape(-1, 2), axis=1) == 0).sum()),
    }


def same_training(a, b, allow=("variant", "config")):
    left, right = [audit.record(audit.ROOT / "train" / (name + ".json")) for name in (a, b)]
    x, y = left["training"], right["training"]
    diff = {k for k in x.keys() | y.keys() if x.get(k) != y.get(k)}
    ensure(diff == set(allow), f"Unexpected differences {diff}")
    if "config" in allow:
        ensure(x["variant"] == "fiber" and y["variant"] == "aggregate", "Variant order")
        ensure(
            x["config"]["aggregate"] is False and {**x["config"], "aggregate": True} == y["config"],
            "Architecture changed",
        )
    ensure(left["count"] == right["count"], "Capacity changed")
    for r, s in zip(left["trace"], right["trace"], strict=True):
        ensure(
            all(r[k] == s[k] for k in ("step", "source", "secondary", "lr")), "Batch order changed"
        )


def updates(name):
    t = audit.record(audit.ROOT / "train" / (name + ".json"))
    run = t["training"]
    step = run.get("probe", 0)
    result = dict(clip=run.get("clip", 1), period=step)
    observed = [r for r in t["trace"] if "relative_update" in r]
    if not step:
        ensure(not observed, "Unexpected samples")
        return result
    expected = sorted(
        set(range(step, run["steps"] + 1, step))
        | {i for i in (1, 16, run["steps"]) if i <= run["steps"]}
    )
    ensure([r["step"] for r in observed] == expected, "Missing optimizer samples")
    values = np.asarray([r["relative_update"] for r in observed])
    ensure(np.isfinite(values).all() and (values >= 0).all(), "Invalid step norm")
    return dict(
        **result,
        samples=len(values),
        median=float(np.median(values)),
        p99=float(np.quantile(values, 0.99)),
        maximum=float(values.max()),
        last=float(values[-1]),
    )


def wearable(name, split, trained, *, root=audit.ROOT):
    dest = root / "inertial"
    m, d = audit.checked(dest / name / (split + ".npz"), digest(audit.MODELS / (name + ".pt")))
    ensure(m["split"] == split and m["trained_on_phone"] is trained, "Exposure mismatch")
    ensure(
        m["data"] == audit.pack_hash("wisdm", split)
        and m["train"] == audit.pack_hash("wisdm", "train"),
        "IMU inputs",
    )
    ensure(
        m["stride"] == inertial_eval.STRIDE and digest(dest / "linear.npz") == m["linear"],
        "Fit mismatch",
    )
    ensure(
        all(len(v) == m["windows"] for v in d.values())
        and len(np.unique(d["row"])) == m["windows"],
        "Window mismatch",
    )
    ids = np.unique(d["participant"]) + 1600
    ensure(
        ids.tolist() == audit.record(audit.streams.DATA / "wisdm" / "index.json")[split]["people"]
        and m["people"] == len(ids),
        "Participant mismatch",
    )
    ensure(
        np.array_equal(d["participant"], d["cluster"] // 18)
        and np.array_equal(d["label"], d["cluster"] % 18),
        "Activity alignment",
    )
    audit.close(inertial_eval.summary(d), m["metrics"])
    return m, d


def publish(name, result, write):
    dest: Path = audit.PAPER / (name + ".json")
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if write:
        dest.write_text(content)
    else:
        ensure(audit.record(dest) == json.loads(content), "Changed report " + name)
