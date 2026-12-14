"""Check the original initialization and forecasts before temporal training.

Pass a path containing a copy of the original fiber package to --original
to reproduce the historical side of the comparison in a separate process.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

from fiber.multimodal import SIZES, FiberJEPA, Signal

SEEDS = (0, 42, 3072)
RECORD = Path("benchmarks/multimodal/initial.json")


def checksum(items):
    h = hashlib.sha256()
    for name, tensor in sorted(items):
        h.update(name.encode("ascii"))
        h.update(str((tensor.dtype, tuple(tensor.shape))).encode("ascii"))
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def probe(seed, temporal=False):
    torch.manual_seed(seed)
    opts = {"temporal": True} if temporal else {}
    config = dataclasses.replace(SIZES["small"], stereo=True, response=True, motion=True, **opts)
    model = FiberJEPA(config).eval()
    original = [
        (k, v) for k, v in model.named_parameters() if not k.startswith("encoder.temporal.")
    ]
    # Keep the generator position obtained after initializing the entire model.
    scene = {
        "state": Signal(torch.randn(3, 64, 6)),
        "touch": Signal(torch.randn(3, 3, 6)),
        "rgb": Signal.now(torch.randint(256, (3, 64, 64, 3), dtype=torch.uint8)),
        "audio": Signal.now(torch.randint(256, (3, 64, 64, 2), dtype=torch.uint8)),
        "text": Signal.now(torch.randint(1, 257, (3, 64))),
        "action": Signal(torch.randn(3, 2, 3)),
    }
    y = model(scene, [("state", 8), ("text", 0), ("audio", 4)], torch.randn(3, 8, 3))
    return dict(
        parameters=sum(v.numel() for _, v in original),
        original=checksum(original),
        forecasts=checksum(zip(("embeddings", "values"), y, strict=True)),
    )


def run(path, write):
    torch.set_num_threads(1)
    new = [probe(k, True) for k in SEEDS]
    if new != [probe(k) for k in SEEDS]:
        raise ValueError("Initialization changed")
    if path:
        root = path.resolve(strict=True)
        program = "import sys,runpy;sys.path.insert(0,sys.argv.pop());runpy.run_path(sys.argv.pop(),run_name='__main__')"
        cmd = [sys.executable, "-c", program, "--prior", str(Path(__file__).resolve()), str(root)]
        if new != json.loads(subprocess.check_output(cmd, text=True, cwd=root)):
            raise ValueError("Older predictor differs")
    if write:
        if not path:
            raise ValueError("Supply the archived source to write a record")
        with RECORD.open("x") as f:
            f.write(
                json.dumps(dict(seeds=SEEDS, models=new, torch=str(torch.__version__)), indent=2)
                + "\n"
            )
    doc = json.loads(RECORD.read_text())
    if doc["seeds"] != list(SEEDS) or [r["original"] for r in doc["models"]] != [
        r["original"] for r in new
    ]:
        raise ValueError("Initialization differs from recorded release")
    # Forecast bytes can differ across processors and BLAS libraries.
    print("Matched on this CPU", SEEDS, "recorded forecast hashes matched", new == doc["models"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path)
    p.add_argument("--prior", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.prior:
        torch.set_num_threads(1)
        print(json.dumps([probe(k) for k in SEEDS]))
    else:
        run(a.original, a.write)
