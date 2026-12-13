"""Validate public input identity and time distributions for single RGB streams."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .catalog import NAMES, OUT, ROOT, measured, read, require

LABEL = {
    "paths": "Paths",
    "shared": "Shared",
    "guided": "Guided search",
    "unified": "Unified",
    "e5": "INTACT E5 Direct",
    "captured": "Shared graph",
    "route_graph": "Guided search graph",
    "unified_graph": "Unified graph",
}
ACCELERATED = {"captured": "shared", "route_graph": "guided", "unified_graph": "unified"}
BASE = ("paths", "shared", "guided", "unified")
DEVICES = {"apple": "Apple M3 Max", "rtx": "RTX PRO 6000", "a100": "A100"}
FOLDERS = {"apple": BASE, "rtx": (*BASE, *ACCELERATED), "a100": (*BASE, *ACCELERATED, "e5")}
SIZES = {"paths": 2861448, "shared": 3008653, "guided": 3008653, "unified": 3588993}
STAGES = ("First plan", "Later plans")
DOSSIER = OUT / "shared"


def audited():
    canonical = {}
    peers = read(ROOT / "shared/peer-size.json")["summary"]["0"]
    earlier = read(ROOT / "shared/familiar.json")["evidence"]["methods"]
    locked = read(ROOT / "shared/transfer/lock.json")["study"]["policies"]["0"]
    guided = read(ROOT / "artifacts/shared-routes.json")["files"]["models/shared/mobility_0.pt"]
    for host, policies in FOLDERS.items():
        folder = DOSSIER / host
        for task, title in NAMES.items():
            reference = read(ROOT / "latency" / (task + ".json"))
            rows = [r["row"] for r in reference["records"]]
            compare = {}
            for method in policies:
                original = ACCELERATED.get(method, method)
                source = folder / (task + "_" + method + ".json")
                data = read(source)
                sha = data["inputs"]
                require(
                    canonical.setdefault(task, sha) == sha and len(sha) == 64,
                    "Timing input mismatch",
                )
                actor = data["policy"]
                driver = "cpu" if host == "apple" else "cuda"
                require(
                    data["task"] == task
                    and data["starts"] == rows
                    and data["method"] == method
                    and len(rows) == 50
                    and data["batch"] == 1
                    and data["warmup"] == 5
                    and data["precision"] == "highest"
                    and data["threads"] == 2
                    and data["backend"] == actor["device"] == driver
                    and DEVICES[host] in data["device"]
                    and actor["seed"] == 0
                    and actor["commit"] == 5
                    and method in data["order"],
                    "Changed timing settings",
                )
                if original == "e5":
                    require(
                        data["order"] == ["e5"]
                        and actor["parameters"] == peers["active"][task]
                        and "E5 Direct" in actor["model"],
                        "E5 architecture",
                    )
                else:
                    require(SIZES[original] == actor["parameters"], "Size mismatch")
                    if original == "guided":
                        require(
                            actor["ckpt"] == guided["sha256"] and actor["forecasts"] == 641,
                            "Calibration digest",
                        )
                    else:
                        spec = (
                            locked[original] if original == "unified" else earlier[original + "_0"]
                        )
                        require(
                            {**spec, "device": driver}
                            == {k: v for k, v in actor.items() if k != "cuda_graph"},
                            "Policy mismatch",
                        )
                require(
                    bool(actor.get("cuda_graph", False)) == (method in ACCELERATED), "Graph label"
                )
                runs = data["runs"]
                ns = np.array([[v["ns"] for v in row] for row in runs])
                require(
                    ns.shape == (50, 5) and np.issubdtype(ns.dtype, np.integer) and ns.min() > 0,
                    "Calls",
                )
                hashes = [v["sha256"] for row in runs for v in row]
                require(all(len(bytes.fromhex(h)) == 32 for h in hashes), "Output hashes")
                if method in ACCELERATED:
                    require(hashes == compare[original], "Graph output differs")
                    parity = read(folder / ("parity_" + original + ".json"))
                    captures = parity["capture_seconds"]
                    size = 10 if original == "unified" else 14
                    require(
                        parity["method"] == original
                        and parity["device"] == data["device"]
                        and parity["torch"] == data["torch"]
                        and parity["inputs"][task] == sha
                        and set(captures) == set(map(str, range(0, 5 * size, 5)))
                        and min(captures.values()) > 0
                        and parity["cases"][task]["calls"] == 265,
                        "Graph validation",
                    )
                else:
                    compare[original] = hashes
                for label, times, warm in zip(STAGES, (ns[:, 0], ns[:, 1:]), (5, 20), strict=True):
                    yield measured(
                        suite="One policy",
                        task=title,
                        model=LABEL[method],
                        device=DEVICES[host],
                        parameters=actor["parameters"],
                        unit=label,
                        threads=data["threads"],
                        times=times / 1e6,
                        source=source,
                        warmups=warm,
                        batch=data["batch"],
                        seed=0,
                    )


def timing_section(rows):
    subset = [r for r in rows if r["suite"] == "One policy"]
    output = [
        "## One controller across tasks",
        "",
        "Each first call receives a pair of RGB frames with zero command history and returns a 25-command plan. The same 50 pairs are used for all controllers on each task. Each later column pools 200 feedback calls with demonstrated controls and fresh observations at commands 5, 10, 15 and 20. The remaining plans have lengths 20, 15, 10 and 5. Values are medians and p95 in milliseconds.",
        "",
        "[Unified controller](../shared/unified.md) · [Timing method](../../experiments/performance/shared.py) · [Graph verification](../../experiments/performance/parity.py) · [How to repeat](shared/README.md)",
        "",
        "Unified has 3,588,993 neural parameters and 1,464 additional calibration values. Guided search uses the wider 641-candidate search with calibration alone. Shared uses 225 candidates. E5 has separate task heads. We count the active model for each task. E5 has 65,726,012 distinct parameters across the four tasks.",
        "",
    ]
    for device in ("A100", "RTX PRO 6000", "Apple M3 Max"):
        output.extend(
            [
                f"### {device}",
                "",
                "| Task | Controller | Parameters | First median | First p95 | Later median | Later p95 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for first in subset:
            if first["device"] != device or first["timed_unit"] != STAGES[0]:
                continue
            later = next(
                v for v in subset if v["source"] == first["source"] and v["timed_unit"] == STAGES[1]
            )
            relative = Path(first["source"]).relative_to(OUT)
            output.append(
                f"| {first['task']} | [{first['model']}]({relative}) | {first['parameters']:,} | {first['median_ms']:.2f} | {first['p95_ms']:.2f} | {later['median_ms']:.2f} | {later['p95_ms']:.2f} |"
            )
        output.append("")
    return output
