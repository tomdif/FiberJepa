"""Use upstream PAARBench's column API from its root with PYTHONPATH=."""

from __future__ import annotations

import json
from pathlib import Path


def run():
    from paarbench.runner import run_column
    from paarbench.settings import SETTINGS

    parent = "fiber_bridge"
    tag = "bridge_no_mix"
    task = "pushobj_shift"
    panel = SETTINGS[task]
    record = json.loads((Path("results") / parent / "pushobj.json").read_text())
    params = record["params"].copy()
    if (
        record["method"] != parent
        or record["setting"] != "pushobj"
        or not record["submission"]
        or params["mix"] != 0.8
    ):
        raise ValueError("Expected a completed source selection")
    params["mix"] = 0.0
    raw = {}
    for seed in panel.test_seeds:
        cohort = f"test{seed}"
        result = run_column(
            panel,
            cohort,
            tag,
            method_name=parent,
            params=params,
            gpus=["0"],
            episode_isolation=False,
        )
        if result.success is None or result.n != panel.cohort_n:
            raise ValueError("Incomplete cohort")
        raw[cohort] = result.to_dict()
        print(cohort, result.n, result.success, flush=True)
    out = Path("results") / tag
    out.mkdir(parents=True, exist_ok=True)
    record = dict(
        method=parent,
        tag=tag,
        setting=task,
        submission=False,
        params=params,
        cohorts=raw,
        pooled_success=sum(r["success"] for r in raw.values()) / len(raw),
    )
    (out / f"{task}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    run()
