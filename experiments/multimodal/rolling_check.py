"""Advance a live encoder on real episode histories and compare with independent dense reads."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, load_checkpoint

from . import audit, mixed, storage, streams, tables
from .download import digest
from .robot_data import ensure

NAMES = tuple(name for name in streams.ALL if name not in ("shear", "speech"))
BATCH = 8
COUNT = 16
SHIFT = 2
TOTAL = (COUNT - 1) * SHIFT
TOL = 1e-4
DEST = audit.PAPER / "rolling"
MEDIA = ("rgb", "wrist", "audio")


def starts(ds):
    """Use the first eligible run from each of eight evenly spaced development episodes."""
    candidates = ds.rows
    ids = candidates[:-TOTAL][candidates[TOTAL:] - candidates[:-TOTAL] == TOTAL]
    episode = ds.data["episode"]
    ids = ids[episode[ids] == episode[ids + TOTAL]]
    _, first = np.unique(episode[ids].numpy(), return_index=True)
    ensure(len(first) >= BATCH, "Need more complete episodes")
    return ids[first[np.linspace(0, len(first) - 1, BATCH, dtype=int)]]


def event(ds, rows, offset, device):
    data = ds.data

    def pull(k):
        return storage.select(data[k], rows + offset).to(device)

    sensors = {k: Signal.now(pull(k)) for k in ("state", "touch") if k in data}
    if offset % SHIFT == 0:
        for k in MEDIA:
            if k in data:
                valid = (pull("step") >= 2) if k == "audio" else None
                sensors[k] = Signal.now(pull(k), valid)
    control = Signal.now(pull("action")) if "action" in data else None
    return sensors, control


def append_hash(h, x):
    for y in x:
        h.update(y.detach().cpu().contiguous().numpy().tobytes())


@torch.inference_mode()
def sequence(bundle, ds, legacy):
    rows = starts(ds)
    model = bundle.model
    device = next(model.parameters()).device
    past = streams.lookback(ds.name)
    cache = None
    if not legacy:
        from fiber.multimodal import RollingContext

        cache = RollingContext(
            model,
            capacity={
                "state": past + 1,
                "touch": past + 1,
                "action": 2,
                "rgb": 2,
                "wrist": 2,
                "audio": 2,
            },
            max_age=past,
        )
    checks = {}
    h = hashlib.sha256()
    total = loaded = prior = questions = 0
    for i in range(-past, TOTAL + 1):
        if cache is not None:
            sensors, action = event(ds, rows, i, device)
            cache.push(i, sensors)
            loaded += BATCH * sum(k in sensors for k in MEDIA)
        if i >= 0 and i % SHIFT == 0:
            w = ds.window(rows + i)
            item = mixed.stage(mixed.request(w), device)
            full = model.observe(item.history)
            expected = model.predict(full, item.requests, item.plan)
            prior += sum(
                len(v.values) * v.values.size(1) for k, v in item.history.items() if k in MEDIA
            )
            questions += len(item.requests) * BATCH
            append_hash(h, (*full, *expected))
            if cache is not None:
                retained = cache.observe(i)
                prediction = model.predict(retained, item.requests, item.plan)
                error = []
                for x, y in zip((*full, *expected), (*retained, *prediction), strict=True):
                    ensure(x.shape == y.shape, "Different output dimensions")
                    error.append(float((x.float() - y.float()).abs().max()) if x.numel() else 0.0)
                ensure(np.isfinite(error).all() and max(error) <= TOL, "Moving-window equivalence")
                checks[str(i)] = dict(
                    memory_error=max(error[:-2]),
                    latent=error[-2],
                    numeric=error[-1],
                    tensor_bytes=cache.tensor_bytes,
                )
            total += BATCH
        # Action t is issued only after measuring and forecasting at t.
        if cache is not None and action is not None and i < TOTAL:
            cache.push(i, {"action": action})
    ensure(total == BATCH * COUNT, "Incomplete stream")
    result = dict(
        source=ds.sha256,
        starts=rows.tolist(),
        history=past + 1,
        rows=total,
        questions=questions,
        dense=h.hexdigest(),
        media_dense=prior,
    )
    if not legacy:
        result.update(media_cached=loaded, steps=checks)
    return result


def run(a):
    audit.start()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    pack = load_checkpoint(a.model, device=a.device)
    summaries = {}
    for name in NAMES:
        ds = streams.load(
            name, "dev", root=a.root, device="cpu", stats=pack.calibration[name].stats
        )
        summaries[name] = sequence(pack, ds, a.legacy)
        print(name, summaries[name]["rows"], summaries[name]["questions"], flush=True)
        del ds
    prior = "legacy_" if a.legacy else ""
    hardware = torch.cuda.get_device_name(a.device) if a.device.type == "cuda" else "cpu"
    info = dict(
        weights=pack.info["sha256"],
        device=hardware,
        torch=str(torch.__version__),
        code=digest(Path(__file__)),
        tolerance=TOL,
        sources=summaries,
    )
    if not a.legacy and a.compare:
        legacy = audit.record(a.compare)
        for k in ("weights", "device", "torch", "code", "tolerance"):
            ensure(legacy[k] == info[k], "Different " + k)
        for k in NAMES:
            for field, value in legacy["sources"][k].items():
                ensure(value == summaries[k][field], "Dense path changed in " + k)
        info["prior"] = digest(a.compare)
    path = a.out / (prior + a.device.type + ".json")
    ensure(not path.exists(), "Do not overwrite results")
    tables.setfile(path, info, True)
    print("Complete", digest(path), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--device", type=torch.device, default="cpu")
    p.add_argument("--legacy", action="store_true")
    p.add_argument("--compare", type=Path)
    run(p.parse_args())
