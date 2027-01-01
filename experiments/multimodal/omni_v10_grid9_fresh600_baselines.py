"""Matched Fresh-600 (`seed=100`, 100 tasks/level) baseline evaluation of original un-distilled EntityFiber-JEPA v2 seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from .omni_v6_grid9 import PUBLISHED_GRID9
from .omni_v7_grid9_scratch_v5 import evaluate_grid9_scratch_v5
from .omni_v10_entity_grid9_v2 import Grid9EntityFiberV2Model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cleanjepa-root", type=Path, default=Path("/root/CleanJepa"))
    p.add_argument("--ckpts", nargs="+", type=Path, default=[
        Path("models/multimodal/fiber_v10_entity_v2_grid9_s0.pt"),
        Path("models/multimodal/fiber_v10_entity_v2_grid9_s42.pt"),
        Path("models/multimodal/fiber_v10_entity_v2_grid9_s3072.pt"),
    ])
    p.add_argument("--out-report", type=Path, default=Path("results/multimodal/omni_v10/entity_v2_fresh600_baselines.json"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    t0 = time.perf_counter()
    device = torch.device(a.device)
    out = {}
    for ckpt in a.ckpts:
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        n_slots = int(ck.get("n_slots", 6))
        model = Grid9EntityFiberV2Model(dim=192, depth=6, heads=6, z_dim=32, n_modes=8, n_slots=n_slots).to(device)
        model.load_state_dict(ck["state"], strict=True)
        h = hashlib.sha256()
        with ckpt.open("rb") as f:
            for ch in iter(lambda: f.read(1 << 20), b""):
                h.update(ch)
        sha = h.hexdigest()
        res_dir = evaluate_grid9_scratch_v5(model, a.cleanjepa_root, device, method="direct", num_tasks=100, seed=100)
        res_fg = evaluate_grid9_scratch_v5(model, a.cleanjepa_root, device, method="fast_guard", num_tasks=100, seed=100)
        res_cem = evaluate_grid9_scratch_v5(model, a.cleanjepa_root, device, method="cem", num_tasks=100, seed=100)
        out[ckpt.stem] = {
            "sha256": sha,
            "fresh_600_direct": res_dir,
            "fresh_600_fast_guard": res_fg,
            "fresh_600_cem": res_cem,
        }
    report = {
        "experiment": "entity_v2_undistilled_fresh600_matched_baselines",
        "num_tasks_per_level": 100,
        "seed": 100,
        "models": out,
        "published_cleanjepa_baselines": PUBLISHED_GRID9,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved matched Fresh-600 baselines -> {a.out_report}", flush=True)


if __name__ == "__main__":
    main()
