"""Compare resident and file-backed batches with the same device-local draws."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch

from . import streams
from .robot_data import ensure
from .train import setup


def signature(w):
    """Hash dtype, shape, time, availability, every value, plan and target."""
    h = hashlib.sha256()

    def put(k, t):
        h.update(k.encode() + b"\0")
        if t is None:
            h.update(b"empty\0")
            return
        h.update(str((t.dtype, tuple(t.shape))).encode() + b"\0")
        h.update(t.detach().cpu().numpy().tobytes(order="C"))

    for k, s in sorted(w.history.items()):
        for member in ("values", "times", "present", "channels"):
            put(k + "." + member, getattr(s, member))
    put("plan", w.plan)
    put("label", w.label)
    for k, t in sorted(w.future.items()):
        put("future." + k, t)
    return h.hexdigest()


def sample(ds, batch, seed):
    generator = torch.Generator(device=ds.device).manual_seed(seed)
    if ds.name == "explore":
        return ds.draw(batch, generator)
    return ds.window(ds.random(batch, generator))


def resident_bytes(ds, device):
    tensors = list(ds.data.values())
    if isinstance(ds, streams.Dataset):
        tensors.extend([ds.rows, ds.history, ds.past, ds.future, ds.command, ds.classes, ds.tokens])
    return sum(
        t.numel() * t.element_size()
        for t in tensors
        if t is not None and t.device.type == device.type
    )


def run(root, cache, device, batch, output):
    setup(device, 72195)
    base = None
    result = {}
    for name in (*streams.ALL, "explore"):
        info = {}
        for mode, folder in (("resident", None), ("mapped", cache)):
            if name == "explore":
                ds = streams.exploration(root, device, base, cache=folder)
            else:
                ds = streams.load(name, root=root, device=device, cache=folder)
            if name == "tworoom":
                base = ds.stats
            ids = [signature(sample(ds, batch, seed)) for seed in (733, 1217, 44231)]
            info[mode] = dict(on_device=resident_bytes(ds, device), batches=ids, training=ds.sha256)
            del ds
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        a, b = info.values()
        ensure(
            a["batches"] == b["batches"] and a["training"] == b["training"],
            "Storage changed a batch",
        )
        result[name] = dict(
            sha256=a["training"],
            batches=a["batches"],
            resident=a["on_device"],
            mapped=b["on_device"],
        )
        print(name, a["on_device"], b["on_device"], "exact", flush=True)
    report = dict(
        batch=batch,
        seeds=[733, 1217, 44231],
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        torch=str(torch.__version__),
        datasets=result,
        total={k: sum(x[k] for x in result.values()) for k in ("resident", "mapped")},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["total"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--cache", type=Path, default=Path("scratch/media59"))
    p.add_argument(
        "--device", type=torch.device, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--output", type=Path, default=Path("benchmarks/multimodal/storage.json"))
    run(**vars(p.parse_args()))
