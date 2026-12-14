"""Re-score complete eight-step predictions with common observations, commands and targets."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multi import grip

from . import analysis, chunk, impulse, reference, trial
from . import chunk_study as study
from . import protocol as p

SEEDS = (0, 42, 3072)
POLICIES = ("fir", "gain", "fiber", "state")
METRICS = ("wrist_mm", "yaw_deg", "jaw", "block_mm")
B = chunk.SIZE
OUT = reference.DIR / "forecast"


def networks():
    manifest = json.loads(Path("benchmarks/artifacts/multi-models.json").read_text())["files"]
    models = {}
    hashes = {}
    for seed in SEEDS:
        for base, prefix in (("fiber", ""), ("state", "state_")):
            file = f"models/{prefix}grip_{seed}.pt"
            name = f"{base}_{seed}"
            hashes[name] = p.digest(file)
            p.check(hashes[name] == manifest[file]["sha256"], "Checkpoint changed")
            models[name] = grip.load(file)
        torch.testing.assert_close(
            models[f"fiber_{seed}"].kernel, models[f"state_{seed}"].kernel, rtol=0, atol=0
        )
    return models, hashes


def local(obs, blocks):
    """Use exactly the block selected at the real observation. No goal or planned pick pose."""
    p.check(
        len(obs) == len(blocks) > 0
        and blocks.dtype.kind in "iu"
        and (blocks >= 0).all()
        and (blocks < (obs.shape[1] - 19) // 9).all(),
        "Selected block",
    )
    obj = obs[:, 19:].reshape(len(obs), -1, 9)[np.arange(len(obs)), blocks]
    angle = 4 * np.arctan2(obj[:, 8], obj[:, 7])
    return np.column_stack((obs[:, :19], obj[:, :3], np.cos(angle), np.sin(angle)))


def boundaries(obs, u, blocks, end):
    """Drop only incomplete bursts. A complete terminal burst has an observed target."""
    n, tail = divmod(len(u), B)
    p.check(n and len(obs) == n + int(tail > 0) and len(blocks) == len(u), "Boundary count")
    y = np.concatenate((obs[1:], end[None, :]))[:n]
    j = blocks[: n * B : B]
    x = local(obs[:n], j)
    goal = local(y, j)
    a = u[: n * B]
    z = np.zeros((len(a), 5 * impulse.HISTORY + 1), dtype=np.float64)
    for lag in range(impulse.HISTORY):
        z[lag:, lag * 5 : lag * 5 + 5] = a[: len(a) - lag]
    z[:, -1] = 1
    # Summing each column first is exact in real arithmetic for a linear FIR.
    return x, a.reshape(-1, B, 5), goal, z.reshape(n, B, -1).sum(1)


def accumulate(x, delta):
    r = x.copy()
    r[:, 12:15] += delta[:, :3]
    a, b = x[:, 15], x[:, 16]
    c, s = np.cos(delta[:, 3]), np.sin(delta[:, 3])
    r[:, 15], r[:, 16] = a * c - b * s, b * c + a * s
    return r


def error(pred, truth):
    p.check(pred.shape == truth.shape and pred.shape[1:] == (24,), "Expected local rows")
    a, b = pred[:, 15], pred[:, 16]
    c, d = truth[:, 15], truth[:, 16]
    angle = np.arctan2(b * c - a * d, a * c + b * d)
    diff = pred - truth
    out = np.column_stack(
        (
            100 * np.linalg.norm(diff[:, 12:15], axis=1),
            np.abs(np.rad2deg(angle)),
            np.abs(diff[:, 17]),
            100 * np.linalg.norm(diff[:, 19:22], axis=1),
        )
    )
    p.check(np.isfinite(out).all(), "Invalid forecast")
    return out


@torch.inference_mode()
def losses(models, coef, x, u, y, lag):
    out = {"hold": error(x, y)}
    kernel = models["fiber_0"].kernel.cpu().numpy().astype(float)
    out["gain"] = error(accumulate(x, u[:, :, :4].sum(axis=1, dtype=float) @ kernel), y)
    out["fir"] = error(accumulate(x, lag @ coef), y)
    a = torch.from_numpy(np.ascontiguousarray(u, dtype=np.float32))
    initial = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    for name, model in models.items():
        chunks = []
        for z, v in zip(initial.split(1024), a.split(1024), strict=True):
            chunks.append(model.rollout(z, v)[:, -1].cpu())
        out[name] = error(torch.cat(chunks).numpy(), y)
    for name in ("fiber", "state"):
        # Average errors, never predictions.
        out[name] = np.mean([out[f"{name}_{s}"] for s in SEEDS], axis=0)
    return out


def batch(key, models, coef):
    m, n, g, t = key
    d, _ = study.read(key)
    _, receipt, proof = study.paths(*key)
    p.check(json.loads(proof.read_text()) == study.stamp(d, receipt), "No matching physics replay")
    episodes = []
    for x, a, b, end in zip(
        trial.split_arrays(d, "inputs", "queries"),
        trial.split_arrays(d, "actions", "length"),
        trial.split_arrays(d, "selection", "length"),
        d["end"],
        strict=True,
    ):
        episodes.append(boundaries(x, a, b[:, 1], end))
    items = tuple(np.concatenate(group) for group in zip(*episodes, strict=True))
    pred = losses(models, coef, *items)
    count = d["length"] // B
    p.check(len(pred["fiber"]) == count.sum() and (count > 0).all(), "Omitted bursts")
    means = {
        k: np.add.reduceat(v, np.r_[0, np.cumsum(count)[:-1]], axis=0) / count[:, None]
        for k, v in pred.items()
    }
    rows = []
    for j, bursts in enumerate(count):
        row = dict(
            policy=m,
            cubes=n,
            task=t,
            group=g,
            index=j,
            reset=int(d["seed"][j]),
            steps=int(d["length"][j]),
            bursts=int(bursts),
            solved=int(d["solved"][j]),
        )
        for k, a in means.items():
            for field, val in zip(METRICS, a[j], strict=True):
                row[f"{k}_{field}"] = round(float(val), 7)
        rows.append(row)
    return rows, p.digest(proof)


def summarize(rows):
    count = len(rows)
    p.check(
        count in (320, 400) and len({r["reset"] for r in rows}) == count, "Incomplete reset list"
    )
    expected = np.repeat(np.arange(6 - count // 80, 6), 80)
    np.testing.assert_array_equal([r["task"] for r in rows], expected)
    result = dict(
        episodes=count,
        commands=sum(r["steps"] for r in rows),
        complete=sum(r["bursts"] for r in rows),
        solved=sum(r["solved"] for r in rows),
        per_metric={},
    )
    for field in METRICS:
        scores = {
            k.removesuffix("_" + field): np.array([r[k] for r in rows])
            for k in rows[0]
            if k.endswith("_" + field)
        }
        differences = {
            k: analysis.uncertainty(scores[k] - scores["fiber"], 80)
            for k in ("state", "fir", "gain", "hold")
        }
        for s in SEEDS:
            differences[f"state_{s}"] = analysis.uncertainty(
                scores[f"state_{s}"] - scores[f"fiber_{s}"], 80
            )
        result["per_metric"][field] = dict(
            means={k: float(v.mean()) for k, v in scores.items()}, minus_fiber=differences
        )
    return result


def read_rows(path, calculated):
    """Compare small cross-platform differences before rebuilding the stored table."""
    with path.open() as f:
        raw = list(csv.DictReader(f))
    p.check(len(raw) == len(calculated), "Count mismatch")
    rebuilt = []
    for reference_row, new in zip(raw, calculated, strict=True):
        p.check(reference_row.keys() == new.keys(), "Missing measure")
        row = {}
        for k, v in new.items():
            w = type(v)(reference_row[k])
            if type(v) is float:
                p.check(abs(w - v) < 0.0005, "Error differs from replay")
            else:
                p.check(v == w, "Row identifier or selection changed")
            row[k] = w
        rebuilt.append(row)
    return rebuilt


def run(n, write=False):
    torch.set_num_threads(1)
    models, hashes = networks()
    coef = impulse.load()
    out = dict(
        n=n,
        study=study.verify(),
        script=p.digest(Path(__file__)),
        models=hashes,
        draws=analysis.DRAWS,
        seed=analysis.SEED,
        ledgers={},
        policies={},
    )
    path = OUT / f"cube{n}.csv"
    rows = []
    for policy in POLICIES:
        receipts = []
        for task in range(1, 6):
            for group in p.GROUPS:
                block, proof = batch((policy, n, group, task), models, coef)
                rows.extend(block)
                receipts.append(proof)
        out["ledgers"][policy] = receipts
        print(n, policy, len(receipts), flush=True)
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        analysis.save(path, analysis.csv_text(rows), True)
    verified = read_rows(path, rows)
    out["ledger"] = p.digest(path)
    for policy in POLICIES:
        selected = [r for r in verified if r["policy"] == policy]
        p.check(len(selected) == 400, "Wrong episode count")
        out["policies"][policy] = dict(all=summarize(selected), tasks2to5=summarize(selected[80:]))
    if n == 16:
        out["primary"] = out["policies"]["fir"]["tasks2to5"]["per_metric"]["wrist_mm"][
            "minus_fiber"
        ]["state"]
        print("primary", out["primary"])
    analysis.save(path.with_suffix(".json"), out, write)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", nargs="+", type=int, choices=study.SIZES)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for n in args.sizes:
        run(n, args.write)
