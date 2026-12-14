"""Audit an optimizer-free multimodal fit and its per-example evaluation records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint

from . import evaluate, listening, speech_control, streams, synchrony, train
from .download import digest
from .robot_data import ensure

ROOT = Path("results/multimodal")
MODELS = Path("models/multimodal")
PAPER = Path("benchmarks/multimodal")


def record(path):
    return json.loads(Path(path).read_text())


def arrays(path):
    with np.load(path, allow_pickle=False) as source:
        d = {k: source[k] for k in source.files}
    ensure(
        all(x.dtype.kind in "buif" and np.isfinite(x).all() for x in d.values()),
        "Invalid numeric archive",
    )
    return d


def pack_hash(source, split):
    return record(streams.DATA / source / "index.json")[split]["sha256"]


def batch_losses(config, log):
    """Replay the full batch schedule, including workers on different sensors."""
    options = config.get("distributed")
    count = options["batches_per_step"] if options is not None else 1
    n = config["steps"]
    ensure(isinstance(count, int) and count > 0 and len(log) == n, "Incomplete batch plan")
    if options is not None:
        ensure(
            options["effective_batch"] == count * config["bs"]
            and options["contrastive_batch"] == config["bs"]
            and options["reduction"] == "mean_before_global_clip",
            "Training batch layout",
        )
        labels = {}
        for source in config["training"]:
            file = streams.DATA / source / "labels.json"
            if file.exists():
                labels[source] = hashlib.sha256(
                    json.dumps(record(file), ensure_ascii=False, separators=(",", ":")).encode()
                ).hexdigest()
        ensure(options["label_sha256"] == labels, "Training labels")
    plan = train.order(config["seed"], n * count, list(config["training"]))
    grouped = {source: [] for source in config["training"]}
    for i, row in enumerate(log):
        block = plan[i * count : (i + 1) * count]
        ensure(
            row["step"] == i + 1 and (row["source"], row["secondary"]) == block[0],
            "Incorrect sampling",
        )
        if options is None:
            ensure("batches" not in row and "workers" not in row, "Unregistered worker run")
            values = [row["loss"]]
        else:
            ensure(
                isinstance(row["workers"], int)
                and row["workers"] > 0
                and count % row["workers"] == 0
                and row["batches"] == [dict(source=k, secondary=b) for k, b in block],
                "Incorrect worker schedule",
            )
            keys = {f"loss_{j}" for j in range(count)}
            ensure(keys == {k for k in row if k.startswith("loss_")}, "Batch loss keys")
            values = [row[f"loss_{j}"] for j in range(count)]
            ensure(
                np.isfinite(values).all()
                and np.isclose(np.mean(values), row["loss"], rtol=1e-6, atol=1e-8),
                "Incorrect average loss",
            )
        for (source, _), value in zip(block, values, strict=True):
            grouped[source].append(value)
    return grouped


def trace(name, *, models=MODELS, root=ROOT):
    """Check optimizer steps, modality order, source membership and loaded parameters."""
    report = record(root / "train" / (name + ".json"))
    config = report["training"]
    log = report["trace"]
    n = config["steps"]
    ensure(len(log) == n and not config["repacked"], "Incomplete or unregistered training")
    for source, checksum in config["training"].items():
        ensure(pack_hash(source, "train") == checksum, "Wrong training inputs")
    grouped = batch_losses(config, log)
    for i, row in enumerate(log):
        ensure(abs(row["lr"] - train.schedule(i, n, config["lr"])) < 1e-12, "Learning rate")
        ensure(
            all(np.isfinite(v) for v in row.values() if isinstance(v, (float, int))),
            "Numerical failure",
        )
    bundle = load_checkpoint(models / (name + ".pt"), sha256=report["checkpoint"])
    ensure(report["count"] == bundle.info["count"], "Parameter count mismatch")
    ensure(
        {k: v.stats for k, v in bundle.calibration.items()} == config["normalization"],
        "Calibration",
    )
    for k, v in config.items():
        if k != "normalization":
            ensure(bundle.info[k] == v, "Training metadata mismatch")
    grad = np.asarray([r["gradient"] for r in log])
    ensure((grad >= 0).all(), "Negative norm")
    per_source = {}
    for source in config["training"]:
        selected = grouped[source]
        ensure(len(selected) > 0, "Empty training stream")
        objective = np.array(selected)
        window = min(128, len(objective) // 2 or 1)
        per_source[source] = dict(
            steps=len(selected),
            window=window,
            first=float(objective[:window].mean()),
            last=float(objective[-window:].mean()),
        )
    return dict(
        sha256=report["checkpoint"],
        parameters=report["count"],
        steps=n,
        seed=config["seed"],
        batch=config["bs"],
        variant=config["variant"],
        size=config["size"],
        hardware=config["device"],
        precision=config["precision"],
        loss=per_source,
        norm_median=float(np.median(grad)),
        norm_p99=float(np.quantile(grad, 0.99)),
        norm_max=float(grad.max()),
        clipped=int((grad > config.get("clip", 1.0)).sum()),
    )


def close(a, b):
    ensure(set(a) == set(b), "Metric keys changed")
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=1e-10, rtol=1e-10, err_msg=k)


def checked(file, checkpoint=None):
    meta = record(file.with_suffix(".json"))
    ensure(digest(file) == meta.get("sha256", meta.get("file")), "Changed raw ledger")
    if checkpoint is not None:
        ensure(checkpoint == meta["model"], "Wrong model")
    return meta, arrays(file)


def panel(name, domain, split, checkpoint, *, root=ROOT, section="eval"):
    file = root / section / name / split / (domain + ".npz")
    m, d = checked(file, checkpoint)
    ensure(
        m["split"] == split and m["source"] == domain and m["data"] == pack_hash(domain, split),
        "Wrong input",
    )
    n = len(d["row"])
    ensure(
        len(np.unique(d["row"])) == n == m["examples"]
        and len(np.unique(d["cluster"])) == m["clusters"],
        "Invalid evaluation sample",
    )
    if section == "recall":
        scores = {
            k: v.mean(dtype=np.float64).item()
            for k, v in d.items()
            if k not in ("row", "cluster", "within_row", "within_cluster")
        }
    else:
        ensure(all(len(v) == n for v in d.values()), "Truncated scores")
        scores = evaluate.public_metrics(d)
    close(scores, m["metrics"])
    return m, d


def specialist(domain, split, *, root=ROOT):
    file = root / "ridge" / split / (domain + ".npz")
    m, d = checked(file)
    ensure(
        m["train"] == pack_hash(domain, "train") and m["source"] == pack_hash(domain, split),
        "Regression data mismatch",
    )
    close(evaluate.public_metrics(d), m["metrics"])
    return m, d


def intervention(kind, name, split, checkpoint, *, root=ROOT):
    m, d = checked(root / kind / name / (split + ".npz"), checkpoint)
    ensure(m["split"] == split, "Wrong split")
    if kind == "voice":
        ensure(
            m["speech"] == pack_hash("speech", split) and m["stats"] == speech_control.summary(d),
            "Mismatched voice total",
        )
        ensure(
            d["voice"].shape == (m["groups"], 2, 2)
            and len(np.unique(d["utterance"])) == m["clips"],
            "Voice groups",
        )
        for mode in speech_control.METHODS:
            ensure(
                np.array_equal(d[mode + "_scores"].argmax(-1), d[mode + "_choice"]),
                "Program selection",
            )
    elif kind == "listening":
        ensure(
            m["source"] == pack_hash("soundact", split) and m["metrics"] == listening.metrics(d),
            "Early audio",
        )
    elif kind == "synchrony":
        ensure(m["data"] == pack_hash("soundact", split), "Recording mismatch")
        close(m["cm"], synchrony.means(d))
        other, rotation = synchrony.substitution(d["cluster"])
        ensure(
            np.array_equal(d["exchange"], d["row"][other])
            and np.array_equal(d["rotate"], d["row"][rotation]),
            "Substitution mismatch",
        )
    else:
        raise ValueError(kind)
    return m, d


def verify_release(label):
    manifest = record(PAPER.parent / "artifacts" / (label + ".json"))
    for path, spec in manifest["files"].items():
        ensure(
            digest(Path(path)) == spec["sha256"] and Path(path).stat().st_size == spec["bytes"],
            "Changed release file " + path,
        )
    return manifest


def start():
    torch.set_num_threads(1)
