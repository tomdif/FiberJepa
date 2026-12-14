"""Bind final continuation files to the original state, source, sampling schedule and trace."""

import argparse
import hashlib
import json

import numpy as np

from fiber.multimodal import load_checkpoint

from . import audit, freeze, spoken, spoken_data, train
from .download import digest
from .robot_data import ensure

RUNS = {
    "shared12_s0": (0, "projected"),
    "shared12_s42": (42, "projected"),
    "shared12_s3072": (3072, "projected"),
    "shared12_sum": (0, "sum"),
    "shared12_new": (0, "captions"),
    "shared12_bridge": (0, "bridge"),
}
CODE = "72a8e5659b4c82d4cf8debf541f6cbdb96dfcda03bf0c23acfebb9014af74e43"
EVALUATOR = "c0f8d53bdd5b0900abe041376180de27506304d74a9acf0a9d95075d2215f803"
STEPS = 26624


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    return dict(
        first=float(values[:512].mean()),
        last=float(values[-512:].mean()),
        median=float(np.median(values)),
        p99=float(np.quantile(values, 0.99)),
        maximum=float(values.max()),
    )


def schedule(spec, trace, sources):
    n = spec["steps"]
    more = spec["mode"] != "captions"
    bridge = spec["mode"] == "bridge"
    order = train.order(spec["seed"] + 30017, n, list(sources)) if more else [(None, None)] * n
    ensure(len(trace) == n, "Incomplete training")
    keys = {
        f"{a}_to_{b}"
        for a in spoken.MODALITIES
        for b in spoken.MODALITIES
        if a != b and (not bridge or "text" in (a, b))
    }
    for i, (r, pair) in enumerate(zip(trace, order, strict=True)):
        ensure(r["step"] == i + 1 and (r["source"], r["secondary"]) == pair, "Rehearsal order")
        ensure(abs(r["lr"] - train.schedule(i, n, spec["lr"])) < 1e-12, "Learning rate")
        ensure(
            all(np.isfinite(v) for v in r.values() if isinstance(v, (float, int))),
            "Nonfinite trace",
        )
        measured = {k for k in r if "_to_" in k and not k.startswith("old_")}
        extra = set() if bridge else {"joint_to_" + spoken.MODALITIES[i % 3]}
        ensure(
            measured == keys | extra and all(0 <= r[k] <= 1 for k in measured), "Wrong directions"
        )
        ensure(("old_loss" in r) == more, "Rehearsal loss")
        ensure(
            r["caption_norm"] >= 0
            and r["rehearsal_norm"] >= 0
            and 0 <= r["preclip"] <= 2.001
            and abs(r["cosine"]) <= 1.001,
            "Gradient trace",
        )
        if not more:
            ensure(r["rehearsal_norm"] == 0 and r["cosine"] == 0, "Unexpected gradients")
        measure = (i + 1) % spec["probe"] == 0 or i + 1 in (1, 16, n)
        ensure(("relative_update" in r) == measure, "Missing weight probe")
    cols = ["loss", "caption_norm", "preclip", "cosine", "relative_update"]
    if more:
        cols.extend(["old_loss", "rehearsal_norm"])
    return dict(
        steps=n,
        conflicts=sum(r["cosine"] < 0 for r in trace),
        clipped=sum(r["preclip"] > 1 for r in trace),
        **{k: summary([r[k] for r in trace if k in r]) for k in cols},
    )


def verify(name, seed, mode):
    previous = f"unified_s{seed}"
    origin = freeze.lookup(previous)["model"]
    parent = load_checkpoint(audit.MODELS / (previous + ".pt"), sha256=origin)
    return verify_child(name, parent, seed, mode, CODE)


def verify_child(name, parent, seed, mode, expected_code, *, count=4436016):
    file = audit.ROOT / "continual" / (name + ".json")
    data = audit.record(file)
    model = load_checkpoint(audit.MODELS / (name + ".pt"), sha256=data["checkpoint"])
    spec = data["continuation"]
    ensure(model.info["continuation"] == spec, "Trace differs from checkpoint")
    ensure(model.info["count"] == data["count"] == count, "Model size")
    ensure(model.calibration == parent.calibration, "Altered normalization")
    info = {k: v for k, v in model.info.items() if k not in ("continuation", "sha256")}
    ensure(info == {k: v for k, v in parent.info.items() if k != "sha256"}, "Altered parent")
    expected = dict(
        mode=mode,
        seed=seed,
        batch=128,
        captions=256,
        steps=STEPS,
        lr=0.00025,
        probe=64,
        precision="bf16",
        parent=parent.info["sha256"],
        source=digest(spoken_data.INDEX),
    )
    ensure(all(spec[k] == v for k, v in expected.items()), "Undeclared training options")
    ensure(
        hashlib.sha256(json.dumps(spec["code"], sort_keys=True).encode()).hexdigest()
        == expected_code,
        "Unregistered implementation",
    )
    stats = schedule(spec, data["trace"], model.info["training"])
    return dict(model=data["checkpoint"], log=digest(file), config=spec, trace=stats)


def run(write=False):
    audit.start()
    out = {name: verify(name, seed, mode) for name, (seed, mode) in RUNS.items()}
    base = out["shared12_s0"]["config"]
    for name, (seed, mode) in RUNS.items():
        if seed == 0:
            ensure(out[name]["config"] == {**base, "mode": mode}, "Unmatched seed-zero study")
    target = freeze.ROOT / "continual.json"
    if write:
        target.parent.mkdir(exist_ok=True, parents=True)
        with target.open("x") as f:
            f.write(json.dumps(out, indent=2, allow_nan=False) + "\n")
    ensure(audit.record(target) == out, "Different continuation records")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    for key, result in run(p.parse_args().write).items():
        print(key, result["model"])
