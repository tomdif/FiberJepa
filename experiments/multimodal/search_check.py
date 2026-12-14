"""Exhaustive retrieval with large galleries. Keep scores separate from model accuracy.

Use separate fresh processes for the two memory measurements. A gallery
always starts in host memory. GPU times include moving each required block.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from fiberjepa import search

from . import audit, latency, spoken, spoken_eval, tables, train
from .download import digest
from .robot_data import ensure

SIZES = (16_384, 131_072, 1_048_576)
QUERIES, DIM, TOP = 128, 128, 10
ROWS, TILE = 128, 4096
SEED = 831041
TRIALS = 5
OUTPUT = audit.PAPER / "search"


def signature(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def fixture(n):
    """The same FP32 values from small integers on each machine."""
    g = torch.Generator().manual_seed(SEED)
    query = torch.randint(-1024, 1025, (QUERIES, DIM), generator=g).float() / 1024
    keys = torch.empty(n, DIM)
    for block in keys.split(TILE):
        block.copy_(torch.randint(-1024, 1025, block.shape, generator=g)).div_(1024)
    return query, keys


def hashed(x):
    # Avoid copying the whole gallery into a temporary bytes object.
    h = hashlib.sha256()
    for block in x.split(TILE):
        h.update(block.contiguous().numpy().tobytes())
    return h.hexdigest()


def vectors(model, split, device):
    """Materialize only photograph queries and independently observed speech targets."""
    ds = spoken.load(split)
    first = spoken_eval.first_index(ds.owner)[0]
    audio, photos = [], []
    for i in range(0, len(ds.owner), 256):
        indices = np.arange(i, min(len(ds.owner), i + 256))
        s = ds.signal("audio", indices, device)
        audio.append(model.target({"audio": s}).cpu())
    for i in range(0, len(first), 256):
        s = ds.signal("rgb", first[i : i + 256], device)
        photos.append(model({"rgb": s}, [("audio", 0)]).latent[:, 0].cpu())
    return torch.cat(photos), torch.cat(audio)


def peak_rss():
    # ru_maxrss is bytes on Darwin and KiB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def run(method, x, y):
    if method == "blocked":
        return search.nearest(x, y, k=TOP, block_size=TILE, query_block_size=ROWS)
    # Ordinary dense reference for untied retrieval. topk alone has no stable
    # order among exact ties. Test that case separately against stable sorting.
    scores = search._unit(x) @ search._unit(y.to(x.device)).T
    best, ids = scores.topk(TOP)
    return search.Ranking(best, ids, len(y))


@torch.inference_mode()
def measure(x, y, device, method, trials=TRIALS):
    q = x.to(device)
    count = len(y)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    run(method, q[:8], y[:1024])
    sync()
    before = peak_rss()
    gpu = device.type == "cuda"
    if gpu:
        allocated = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    ns = []
    first = None
    for _ in range(trials):
        sync()
        start = time.perf_counter_ns()
        scores, ids, n = run(method, q, y)
        sync()
        ns.append(time.perf_counter_ns() - start)
        ensure(n == count and torch.isfinite(scores).all(), "Invalid results")
        if first is not None:
            ensure(torch.equal(ids, first[1]) and torch.equal(scores, first[0]), "Repeat changed")
        else:
            first = (scores, ids)
    delta = torch.cuda.max_memory_allocated(device) - allocated if gpu else None
    peak = peak_rss()
    item = dict(
        ns=ns,
        median_ms=statistics.median(ns) / 1e6,
        start_high_water_bytes=before,
        high_water_bytes=peak,
        increase_bytes=peak - before,
        extra_device_bytes=delta,
    )
    return item, first[0].cpu(), first[1].cpu()


def compare(reference, actual):
    values, indices = reference
    scores, ids = actual
    changed = ids != indices
    return dict(
        top_one_changes=int(changed[:, 0].sum()),
        rank_changes=int(changed.sum()),
        membership_changes=int((ids.sort(1).values != indices.sort(1).values).any(1).sum()),
        max_score_error=float((scores - values).abs().max()),
        reference_indices=signature(indices),
        blocked_indices=signature(ids),
    )


def header(device):
    return dict(
        device=device.type,
        hardware=torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        if platform.system() == "Darwin"
        else platform.machine(),
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        top=TOP,
        tile=TILE,
        rows=ROWS,
        seed=SEED,
        trials=TRIALS,
        runner=digest(Path(__file__)),
        search=digest(Path(search.__file__)),
    )


def setup(device):
    train.setup(device, 0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def synthetic(a, device):
    # Start one process per measurement so an earlier peak cannot mask growth.
    rows = []
    for n in SIZES:
        records = {}
        for mode in ("dense", "blocked"):
            args = [
                sys.executable,
                "-m",
                "experiments.multimodal.search_check",
                "--host",
                a.host,
                "--worker",
                mode,
                "--n",
                str(n),
            ]
            records[mode] = json.loads(subprocess.check_output(args, text=True))
        ensure(records["dense"]["inputs"] == records["blocked"]["inputs"], "Fixture changed")
        pair = compare(
            *((torch.tensor(v["scores"]), torch.tensor(v["indices"])) for v in records.values())
        )
        items = {m: r["metrics"] for m, r in records.items()}
        row = dict(n=n, shape=[QUERIES, n, DIM], inputs=records["dense"]["inputs"], **items, **pair)
        rows.append(row)
        print(
            n, *(round(r["median_ms"], 3) for r in items.values()), pair["rank_changes"], flush=True
        )
    return dict(**header(device), rows_synthetic=rows)


@torch.inference_mode()
def actual(a, device):
    from fiber.multimodal import load_checkpoint

    model = a.model.stem
    sha = tables.identity(model)
    net = load_checkpoint(a.model, device=device, sha256=sha)
    q, y = vectors(net.model, a.split, device)
    dense = measure(q, y, device, "dense")
    blocked = measure(q, y, device, "blocked")
    pair = compare(dense[1:], blocked[1:])
    result = dict(
        **header(device),
        model=model,
        weight=sha,
        split=a.split,
        shape=[len(q), len(y), q.size(1)],
        inputs=[hashed(q), hashed(y)],
        dense=dense[0],
        blocked=blocked[0],
        **pair,
    )
    print(result["shape"], pair)
    return result


def main(a):
    device = torch.device("cpu" if a.host == "apple" else "cuda")
    setup(device)
    if a.worker:
        x, y = fixture(a.n)
        summary, scores, ids = measure(x, y, device, a.worker)
        print(
            json.dumps(
                dict(
                    inputs=[hashed(x), hashed(y)],
                    metrics=summary,
                    scores=scores.tolist(),
                    indices=ids.tolist(),
                )
            )
        )
        return
    ensure(latency.HARDWARE[a.host] in header(device)["hardware"], "Unexpected hardware")
    dest = a.out / (a.host + ("_" + a.model.stem + "_" + a.split if a.model else "") + ".json")
    ensure(not dest.exists(), "Use a separate destination")
    result = actual(a, device) if a.model else synthetic(a, device)
    tables.setfile(dest, result, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", required=True, choices=latency.HARDWARE)
    p.add_argument("--model", type=Path)
    p.add_argument("--split", choices=("dev", "val"), default="dev")
    p.add_argument("--worker", choices=("dense", "blocked"), help=argparse.SUPPRESS)
    p.add_argument("--n", type=int, choices=SIZES, help=argparse.SUPPRESS)
    p.add_argument("--out", type=Path, default=OUTPUT)
    main(p.parse_args())
